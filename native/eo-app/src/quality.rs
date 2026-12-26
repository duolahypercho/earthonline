//! `--quality low|medium|high|hyper` and the lighting switches.
//!
//! A tier expands to settings once every argument has been read
//! (`Switches::apply`); a per-feature switch given anywhere on the line wins
//! over the tier. `medium` is the default, so `--quality medium` is the same
//! as no flag; it expands to the street look (`--grime 1`, `--stand-ins`,
//! `--surveyed-furniture`, `--tree-basins`), which the owner approved as the default on
//! 2026-11-20 after the citywide street audit, with `--tree-basins`;
//! `--no-grime`, `--no-stand-ins`, `--no-surveyed-furniture` and
//! `--no-tree-basins` give the frame before it.
//!
//! | Tier | Sets |
//! | --- | --- |
//! | low | `--shadow-map 2048`, `--no-ssr`, `--no-contact-shadows`, `--sky-quality low`, `--no-ao`, `--no-shafts`, `--no-bloom`, `--surveyed-furniture`, `--tree-basins`, `--tsr`, `--rcas`, `--motion-vectors`, `--aniso-16x`, `--procedural-aa` |
//! | medium | `--grime 1`, `--stand-ins`, `--surveyed-furniture`, `--tree-basins` (the street look, made the default with the owner's approval of 2026-11-20) |
//! | high | `--cascade-blend`, `--far-shadows 1`, `--ambient-volume 1` (with `--ground-bounce`), `--light-shadows 16`, `--headlight-shadows 2`, `--lit-fog 1`, `--god-rays`, `--marine-fog`, `--smooth-time`, `--shadow-slope-bias`, `--grime 1`, `--street-life 1`, `--stand-ins`, `--photo-finish 1`, `--facade-clutter 1`, `--shop-light 1`, `--neon-lights`, `--car-detail 1`, `--surveyed-furniture`, `--tree-basins`, `--look cinematic`, `--water-wind-texture`, `--water-lean`, `--aaa-buildings`, `--street-pbr`, `--wet-surfaces`, `--wet-relief`, `--screen-reflect`, `--lamp-streaks`, `--rear-lamps`, `--signal-spill`, `--vehicle-signal-lights`, `--night-photometry`, `--lit-rooms`, `--room-depth`, `--office-floors`, `--lamp-bounce`, `--lamp-units`, `--luminaires`, `--tsr`, `--taa-polish`, `--aniso-16x`, `--procedural-aa`, `--rcas`, `--auto-exposure-v2`, `--dof`, `--motion-blur`, `--bloom-karis`, `--motion-vectors` |
//! | hyper | high, then `--shadow-map 4096`, `--sky-quality high`, `--far-shadows 2`, `--ambient-volume 2`, `--probe-grid 2`, `--light-shadows 48`, `--light-shadow-moving`, `--headlight-shadows 8`, `--lit-fog 2`, `--grime 2`, `--street-life 2`, `--photo-finish 2`, `--facade-clutter 2`, `--shop-light 2`, `--car-detail 2`, `--surveyed-furniture`, `--tree-basins`, `--look cinematic` |
//!
//! Each tier has its own frame budget for the bench's checks (`budget_ms`).
//! `--water-wind-texture` (the sea's cat's-paw gust patches, the tidal jet's
//! rough water through the Golden Gate and the rotated re-read of the chop
//! cascade; eo-render water.rs `FEAT_WIND`) and `--water-lean` (the
//! anisotropic cascade fade and the sub-pixel slope variance; eo-water
//! `switches::LEAN`) are sea detail the high and hyper tiers turn on; each
//! `--no-` form turns it off wherever it stands. Together they cost the
//! medium water pass about 0.5 ms on `bay` (3.1 -> 2.6 ms without them,
//! with the features compiled in as constants), so medium leaves them out.
//! The tiers are tuned to those budgets on the bench paths (stage T2): the
//! probe grid is hyper's alone, because every lit pixel reading two probes
//! cost high 4.9 ms on `city_overview` (20.3 -> 15.4 ms median without it);
//! low also drops the surface occlusion pass, the sun shafts and the bloom
//! (0.3-0.6 ms on the street paths). `--no-ao` and `--no-bloom` have no
//! positive form, so the low tier always drops them; `--shafts` / `--no-shafts`
//! and `--fog` / `--no-fog` override the tier wherever they stand.
//! The lighting switches take an optional level; with none they take the
//! `high` tier's (`--probe-grid`, which high leaves off, takes 1):
//! `--far-shadows [1|2]`, `--ambient-volume [1|2]`, `--probe-grid [1|2]`,
//! `--light-shadows [N]` (lamps, rounded up to a multiple of 16, at most 48), `--headlight-shadows [N]` (vehicles),
//! `--lit-fog [1|2]`; and the plain `--cascade-blend`,
//! `--light-shadow-moving`, `--smooth-time`. Each has a `--no-` form.
//! `--ground-bounce` (light bounced up from the sunlit ground) lives in the
//! ambient volume: it is on whenever the volume is, unless
//! `--no-ground-bounce`, and never without the volume.
//! `--shadow-slope-bias` (the sun cascades' casters drawn with a
//! slope-scaled depth bias, so surfaces the sun grazes stop shadowing
//! themselves; `LookOptions::shadow_slope_bias`) is a shadow setting the
//! high and hyper tiers turn on, with its `--no-` form.
//! `--grime [1|2]` (surface weathering that reads at normal viewing
//! distance, stage W1; `LookOptions::grime`, eo-render weathering.rs) is a
//! surface setting the high (1) and hyper (2) tiers turn on; with no value it
//! takes 1; `--no-grime` turns it off wherever it stands.
//! `--street-life [1|2]` (litter and leaves, graffiti, posters and stickers,
//! stage W2b; `LookOptions::street_life`, eo-render street_life.rs) is a
//! surface setting the high (1) and hyper (2) tiers turn on, as `--grime`:
//! no value takes 1, `--no-street-life` turns it off wherever it stands.
//! `--stand-ins` (procedural models for street-prop kinds whose GLB is absent
//! from the checkout, stage W2a; `Props2Args::stand_ins`) is on in the high and
//! hyper tiers, with its `--no-` form; off, the grey proxies as before.
//! `--photo-finish [1|2]` (a camera's response, sensor noise and lens in the
//! post pass, San Francisco's measured air in the sky, a lens's bloom, stage
//! W4; `LookOptions::photo_finish`, eo-render photo.rs) is a finish the high
//! (1) and hyper (2) tiers turn on, as `--grime`: no value takes 1,
//! `--no-photo-finish` turns it off wherever it stands.
//! `--facade-clutter [1|2]` (fire escapes, awnings, signs, shutters,
//! downspouts, meters and roof clutter on the kit buildings, stage W3;
//! `Args::facade_clutter`, eo-kit clutter.rs; level 2 adds window air
//! conditioners, front dishes, scaffolding and boarded shops) is a world
//! detail the high (1) and hyper (2) tiers turn on, as `--grime`: no value
//! takes 1, `--no-facade-clutter` turns it off wherever it stands.
//! `--shop-light [1|2]` (the shop windows lit at night by their trade's
//! hours, colour and luminance, spilling onto the sidewalk, stage N1;
//! `SkyOptions::shop_light`, eo-render shop_lights.rs; 1 within 160 m of the
//! eye, 2 out to the light clusters' 300 m with two lights a window) is a
//! night setting the high (1) and hyper (2) tiers turn on, as `--grime`: no
//! value takes 1, `--no-shop-light` turns it off wherever it stands.
//! `--surveyed-furniture` (eo-props `furniture::surveyed_first`: the hashed
//! furniture walk leaves empty a slot it gives to a kind rare on SF footways,
//! and one it gives to a street-commerce kind away from a trading frontage;
//! `Props2Args::surveyed_furniture`) is on in every tier;
//! `--no-surveyed-furniture` gives the JS walk as ported.
//! `--tree-basins` (eo-props `basins`: a soil and mulch basin under each street
//! tree on a footway, sized by the footway from Director's Order 187,246;
//! `Props2Args::tree_basins`) is on in every tier; `--no-tree-basins` gives
//! the trees standing on bare paving as before.
//! `--car-detail [1|2]` (the cars' detail: the far slot a simplified body
//! instead of three boxes, eo-agents `far_body`, and the nearest cars kept at
//! full detail further out, eo-render `Tiers::with_car_detail`; `Args::car_detail`)
//! is a detail setting the high (1) and hyper (2) tiers turn on, as `--grime`:
//! no value takes 1, `--no-car-detail` turns it off wherever it stands.
//! `--look default|cinematic` (the look profile, the cinematic look plan's
//! stage L0; `LookOptions::look` and `SkyOptions::cinematic`, eo-look
//! `cinematic`: a graded open-world tone, grade and light palette whose
//! departures from the default's physical references are listed in
//! `CINEMATIC_DEVIATIONS`) is a look the high and hyper tiers turn on;
//! `--no-look` (the same as `--look default`) turns it off wherever it stands.
//!
//! The world switches `--structures` and `--tunnels` (and their `--no-`
//! forms) are read here too, so every parser takes them alike; no tier sets
//! them (they change collision and traffic, so client and server must agree).
//! `--tunnels` matters only with `--structures`; the last of a switch and its
//! `--no-` form wins.

use crate::Args;
use anyhow::{Result, anyhow, bail};
use eo_data::external::{self, Set};
use eo_render::look::{LightingOptions, LookProfile};

/// Resolve the optional collection only when loading the selected agent library.
/// This keeps parser probes independent of local assets and lets the last flag win.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActorSource {
    External,
    Directory(std::path::PathBuf),
}

const METAHUMAN_CROWD: Set = Set { env: "EO_METAHUMAN_CROWD", dir: "metahuman-crowd" };

impl ActorSource {
    fn resolve_with(&self, set: Set, var: Option<std::ffi::OsString>, repo: Option<&std::path::Path>) -> Result<std::path::PathBuf> {
        match self {
            Self::Directory(path) => Ok(path.clone()),
            Self::External => set.resolve(var, repo).ok_or_else(|| {
                anyhow!("--{} requires DIR or {} with --no-external", set.dir, set.env)
            }),
        }
    }

    fn root(&self, set: Set, repo: &std::path::Path) -> Result<std::path::PathBuf> {
        self.resolve_with(set, std::env::var_os(set.env), external::default_enabled().then_some(repo))
    }

    pub fn fit_root(&self, repo: &std::path::Path) -> Result<std::path::PathBuf> {
        self.root(Set { env: "EO_METAHUMAN_FIT", dir: "metahuman-fit" }, repo)
    }

    fn checked_collection(set: Set, root: std::path::PathBuf) -> Result<std::path::PathBuf> {
        if !root.join("cast.json").is_file() {
            bail!("--{}: missing cast.json in {}. Supply DIR or set {} to a cooked collection.", set.dir, root.display(), set.env);
        }
        Ok(root)
    }

    pub fn checked_root(&self, repo: &std::path::Path) -> Result<std::path::PathBuf> {
        Self::checked_collection(external::METAHUMAN_ACTOR, self.root(external::METAHUMAN_ACTOR, repo)?)
    }

    pub fn crowd_root(&self, repo: &std::path::Path, npc: NpcLifeOptions) -> Result<Option<std::path::PathBuf>> {
        self.crowd_root_with(npc, std::env::var_os(METAHUMAN_CROWD.env), external::default_enabled().then_some(repo))
    }

    fn crowd_root_with(
        &self,
        npc: NpcLifeOptions,
        var: Option<std::ffi::OsString>,
        repo: Option<&std::path::Path>,
    ) -> Result<Option<std::path::PathBuf>> {
        use eo_agents::humans::BodyStyle;
        anyhow::ensure!(
            npc.human_generator.is_some() && matches!(npc.human_body, BodyStyle::Fitted | BodyStyle::Sculpted | BodyStyle::Closeup),
            "--metahuman-crowd requires --human-generator --human-body"
        );
        // A region package may omit the optional set. An explicit location,
        // broken link or partial installation must still report its error.
        let optional = matches!(self, Self::External) && var.as_ref().is_none_or(|v| v.is_empty());
        let root = self.resolve_with(METAHUMAN_CROWD, var, repo)?;
        if optional && matches!(root.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
            return Ok(None);
        }
        Self::checked_collection(METAHUMAN_CROWD, root).map(Some)
    }
}

/// The game sets the population independently of graphics quality. The
/// individual preset masks retain their reference values for comparisons.
/// Bits 3 and 4 and up are kept for the walkable
/// supermarket and the near-field hero, which extend these options.
pub const NPC_ROUTINES: u32 = 1 << 0;
pub const NPC_VEHICLES: u32 = 1 << 1;
pub const NPC_SOCIAL: u32 = 1 << 2;
pub const NPC_PROPS: u32 = 1 << 5;
/// What `--npc-life` turns on: daily routines, residents' cars and stalls,
/// social encounters, handheld props.
pub const NPC_LIFE_SIM_MASK: u32 = NPC_ROUTINES | NPC_VEHICLES | NPC_SOCIAL | NPC_PROPS;

/// (`--npc-hero`) The near-field hero's parts (bit 3 stays the supermarket's).
/// Off on plain runs and every `--quality` tier; on by default in `--play` and
/// `--play-look` via `play::play_tier` (`--no-npc-hero` or granular `--no-people-*`
/// / `--no-hero-probe` switches override cleanly).
pub const NPC_LIVE_POSE: u32 = 1 << 4;
pub const NPC_HD_HEAD: u32 = 1 << 6;
pub const NPC_MORPHS: u32 = 1 << 7;
pub const NPC_SSS: u32 = 1 << 8;
pub const NPC_EYES: u32 = 1 << 9;
pub const NPC_HAIR_HQ: u32 = 1 << 10;
pub const NPC_HERO_CAST: u32 = 1 << 11;
pub const NPC_WRINKLES: u32 = 1 << 12;
pub const NPC_FUR: u32 = 1 << 13;
/// (`--player-dna`) The unified digital-human pack and its strand hair.
pub const NPC_HUMAN_DNA: u32 = 1 << 14;
pub const NPC_STRAND_HAIR: u32 = 1 << 15;
pub const NPC_HERO_PROBE: u32 = 1 << 16;
/// (`--portrait-dof`, with `--npc-hero` or `--player-dna`, under the camera model) the depth
/// of field focused on the nearest hero's eyes. A camera choice that blurs the whole frame
/// behind the hero, so a switch of its own: `--npc-hero` alone leaves the frame's focus as it was.
pub const NPC_PORTRAIT_DOF: u32 = 1 << 17;
pub const NPC_INSET_SHADOWS: u32 = 1 << 18;
pub const NPC_EYE_CHART: u32 = 1 << 19;
pub const NPC_STRAND_DEPTH_ORDER: u32 = 1 << 20;
pub const NPC_PEOPLE_WARDROBE: u32 = 1 << 21;
/// Local, fitted actor. Adds a mouth rig and screen-dependent groom detail.
pub const NPC_PEOPLE_PORTRAIT: u32 = 1 << 22;
/// What `--npc-hero` turns on: live poses (IK, car entry and exit, seated drivers with
/// `--npc-life`'s cars), HD heads and morphs, subsurface skin, eyes, hair, the close-up
/// cast, wrinkles, fuzz and stubble, and the hero probe.
pub const NPC_HERO_MASK: u32 = NPC_LIVE_POSE | NPC_HD_HEAD | NPC_MORPHS | NPC_SSS | NPC_EYES | NPC_HAIR_HQ | NPC_HERO_CAST | NPC_WRINKLES | NPC_FUR | NPC_HERO_PROBE;
/// What `--player-dna` turns on: the people (the player among them) from the unified
/// digital-human pack, with their strand hair.
pub const NPC_PLAYER_DNA_MASK: u32 = NPC_HUMAN_DNA | NPC_STRAND_HAIR;
/// The hero renderer's parts, any switch's.
pub const NPC_HERO_ALL: u32 = NPC_HERO_MASK | NPC_PLAYER_DNA_MASK | NPC_PORTRAIT_DOF | NPC_INSET_SHADOWS | NPC_EYE_CHART | NPC_STRAND_DEPTH_ORDER | NPC_PEOPLE_WARDROBE | NPC_PEOPLE_PORTRAIT;
const _: () = assert!(NPC_HERO_ALL & NPC_LIFE_SIM_MASK == 0 && NPC_HERO_ALL & (1 << 3) == 0);

/// (`--npc-life` / `--no-npc-life`, `--npc-hero`, `--player-dna`) The resident NPC
/// life and near-field hero switches, resolved. All off by default (`OFF`), on every tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NpcLifeOptions {
    pub daily: bool,
    /// Persistent residents with daily schedules and A* trips (eo-sim `life`).
    pub routines: bool,
    /// Residents' own cars, kerb stalls, door and lock animation (eo-sim `stalls`).
    pub vehicles: bool,
    /// Relationships, awareness, chats and conflicts (eo-sim `social`).
    pub social: bool,
    /// Handheld props in residents' hands (eo-agents `props`).
    pub props: bool,
    /// Post-blend grip constraints for live walkers with emitted bags and cups.
    pub carry_grip: bool,
    /// (`--no-npc-dogs`) The companion dogs drawn as before (the box dog, no
    /// leash) instead of the skinned bulldog on its leash. Kept whatever the
    /// order of `--npc-life` and `--no-npc-dogs` on the line; not a part bit.
    pub no_dogs: bool,
    /// (`--npc-behavior`) Opt-in predictive NPC memory, kinematic intent,
    /// Boltzmann tactical reactions, spoken dialogue director & micro-behavior cues (off by default).
    pub behavior: bool,
    /// Local planning is explicitly enabled, even with the living bundle.
    pub llm_mind: bool,
    /// (`--npc-live-motion`) Opt-in near-field live NPC animation, inertialization,
    /// eyes->head->shoulders anticipation, co-articulated lip-sync & conversational gestures (off by default).
    pub live_motion: bool,
    /// (`--npc-voice`) Opt-in real-time spatialized neural NPC voice engine & 60 Hz viseme pipeline (off by default).
    pub voice: bool,
    /// (`--npc-realism`) Opt-in photorealistic character skin/flush/sweat/eye/wetness/cloth/grounding shaders (off by default).
    pub realism: bool,
    /// (`--npc-stories`) Opt-in autonomous street stories, corner hangouts, humane unhoused routines,
    /// escalating shove-to-brawl, occupied carjacking, store robbery & witness 911 police dispatch (off by default).
    pub stories: bool,
    /// (`--npc-raw-dialogue`) Opt-in gritty street dialogue register (`DialogueRegister::RawStreet`)
    /// for heated confrontations (explicit opt-in only; off by default even under `--npc-living`).
    pub raw_dialogue: bool,
    /// (`--npc-hero`) the near-field live poses (eo-agents `pose_pool`).
    pub live_pose: bool,
    /// (`--npc-hero`) the HD head, hair and body maps, tangents, thickness and roles.
    pub hd_head: bool,
    /// (`--npc-hero`) the 67 facial blendshapes.
    pub morphs: bool,
    /// (`--npc-hero`) the separable subsurface blur on the heroes' skin.
    pub sss: bool,
    /// (`--npc-hero`) the eyes' wet cornea, iris and caustics.
    pub eyes: bool,
    /// (`--npc-hero`) the Marschner hair shading (R, TT, TRT).
    pub hair_hq: bool,
    /// (`--npc-hero`) the close-up cast for the residents' hero candidates.
    pub hero_cast: bool,
    /// (`--npc-hero`) the expression wrinkles.
    pub wrinkles: bool,
    /// (`--npc-hero`) the cloth fuzz and the stubble shells.
    pub fur: bool,
    /// (`--player-dna`) the unified digital-human pack.
    pub human_dna: bool,
    /// Runtime cast seed. Does not affect the simulated population.
    pub human_generator: Option<u64>,
    /// Fitted silhouettes for the original cast. No simulation or network bit.
    pub human_body: eo_agents::humans::BodyStyle,
    /// (`--shared-skeleton`, with `--human-generator`) the original cast on
    /// the crowd's own skeletons, moved by the crowd's clips. No simulation or
    /// network bit.
    pub human_skeleton: bool,
    /// Bake optional motion packs on the generator bind, keeping fitted actors compatible.
    pub human_motions: bool,
    /// Cook a complementary outfit and frame for each fitted resident, when available.
    pub resident_variants: bool,
    pub no_human_cache: bool,
    /// Source when unset, varied when requested. A negative switch closes both style overrides.
    pub portrait_hair: Option<bool>,
    pub portrait_hair_all: Option<bool>,
    pub portrait_sculpt: bool,
    pub portrait_tint: bool,
    pub human_recipes: bool,
    /// Fit adult body profiles once on the generator's existing binds.
    pub human_proportions: bool,
    /// (`--player-dna`) the digital humans' strand hair.
    pub strand_hair: bool,
    /// (`--npc-hero`) the hero's street reflection and bounce probe.
    pub hero_probe: bool,
    /// (`--portrait-dof`, with a hero switch, under the camera model) the portrait focus on
    /// the nearest hero's eyes.
    pub portrait_dof: bool,
    /// Launch-only, requires a calibrated HD head and the live hero pipeline.
    pub inset_shadows: bool,
    /// Use the source globe chart for the authored iris and corneal masks.
    pub eye_chart: bool,
    /// Blend measured scalp sections in camera depth order after resolve.
    pub strand_depth_order: bool,
    pub people_wardrobe: bool,
    pub people_portrait: bool,
}

impl NpcLifeOptions {
    pub const OFF: Self = Self::from_mask(0);

    pub const fn from_mask(mask: u32) -> Self {
        Self {
            daily: false,
            routines: mask & NPC_ROUTINES != 0,
            vehicles: mask & NPC_VEHICLES != 0,
            social: mask & NPC_SOCIAL != 0,
            props: mask & NPC_PROPS != 0,
            carry_grip: false,
            no_dogs: false,
            behavior: false,
            llm_mind: false,
            live_motion: false,
            voice: false,
            realism: false,
            stories: false,
            raw_dialogue: false,
            live_pose: mask & NPC_LIVE_POSE != 0,
            hd_head: mask & NPC_HD_HEAD != 0,
            morphs: mask & NPC_MORPHS != 0,
            sss: mask & NPC_SSS != 0,
            eyes: mask & NPC_EYES != 0,
            hair_hq: mask & NPC_HAIR_HQ != 0,
            hero_cast: mask & NPC_HERO_CAST != 0,
            wrinkles: mask & NPC_WRINKLES != 0,
            fur: mask & NPC_FUR != 0,
            human_dna: mask & NPC_HUMAN_DNA != 0,
            human_generator: None,
            human_body: eo_agents::humans::BodyStyle::Original,
            human_skeleton: false,
            human_motions: false,
            resident_variants: false,
            no_human_cache: false,
            portrait_hair: None,
            portrait_hair_all: None,
            portrait_sculpt: false,
            portrait_tint: false,
            human_recipes: false,
            human_proportions: false,
            strand_hair: mask & NPC_STRAND_HAIR != 0,
            hero_probe: mask & NPC_HERO_PROBE != 0,
            portrait_dof: mask & NPC_PORTRAIT_DOF != 0,
            inset_shadows: mask & NPC_INSET_SHADOWS != 0,
            eye_chart: mask & NPC_EYE_CHART != 0,
            strand_depth_order: mask & NPC_STRAND_DEPTH_ORDER != 0,
            people_wardrobe: mask & NPC_PEOPLE_WARDROBE != 0,
            people_portrait: mask & NPC_PEOPLE_PORTRAIT != 0,
        }
    }

    pub const fn mask(self) -> u32 {
        (self.routines as u32 * NPC_ROUTINES)
            | (self.vehicles as u32 * NPC_VEHICLES)
            | (self.social as u32 * NPC_SOCIAL)
            | (self.props as u32 * NPC_PROPS)
            | (self.live_pose as u32 * NPC_LIVE_POSE)
            | (self.hd_head as u32 * NPC_HD_HEAD)
            | (self.morphs as u32 * NPC_MORPHS)
            | (self.sss as u32 * NPC_SSS)
            | (self.eyes as u32 * NPC_EYES)
            | (self.hair_hq as u32 * NPC_HAIR_HQ)
            | (self.hero_cast as u32 * NPC_HERO_CAST)
            | (self.wrinkles as u32 * NPC_WRINKLES)
            | (self.fur as u32 * NPC_FUR)
            | (self.human_dna as u32 * NPC_HUMAN_DNA)
            | (self.strand_hair as u32 * NPC_STRAND_HAIR)
            | (self.hero_probe as u32 * NPC_HERO_PROBE)
            | (self.portrait_dof as u32 * NPC_PORTRAIT_DOF)
            | (self.inset_shadows as u32 * NPC_INSET_SHADOWS)
            | (self.eye_chart as u32 * NPC_EYE_CHART)
            | (self.strand_depth_order as u32 * NPC_STRAND_DEPTH_ORDER)
            | (self.people_wardrobe as u32 * NPC_PEOPLE_WARDROBE)
            | (self.people_portrait as u32 * NPC_PEOPLE_PORTRAIT)
    }

    /// (`--npc-hero`, `--player-dna`) Whether any part of the hero renderer is on.
    pub const fn any_hero(self) -> bool {
        self.mask() & NPC_HERO_ALL != 0
    }

    /// (`--npc-hero`, `--player-dna`) The hero renderer's switches (eo-render `people_hero`).
    pub fn hero_features(self) -> eo_render::people_hero::HeroPeopleFeatures {
        eo_render::people_hero::HeroPeopleFeatures {
            hd_head: self.hd_head,
            morphs: self.morphs,
            sss: self.sss,
            eyes: self.eyes,
            hair_hq: self.hair_hq,
            live_pose: self.live_pose,
            hero_cast: self.hero_cast,
            wrinkles: self.wrinkles,
            fur: self.fur,
            human_dna: self.human_dna,
            strand_hair: self.strand_hair,
            hero_probe: self.hero_probe,
            portrait_dof: self.portrait_dof,
            inset_shadows: self.inset_shadows,
            eye_chart: self.eye_chart,
            strand_depth_order: self.strand_depth_order,
            people_wardrobe: self.people_wardrobe,
            people_portrait: self.people_portrait,
        }
    }

    /// `--npc-life` (true) or `--no-npc-life` (false).
    pub const fn life(on: bool) -> Self {
        Self::from_mask(if on { NPC_LIFE_SIM_MASK } else { 0 })
    }

    /// Whether an eo-sim life subsystem runs (a `LifeSim` is attached to the region).
    pub const fn any_sim(self) -> bool {
        self.routines || self.vehicles || self.social || self.behavior || self.stories
    }

    /// Whether any part is on.
    pub const fn any(self) -> bool {
        self.mask() != 0 || self.behavior || self.live_motion || self.voice || self.realism || self.stories || self.raw_dialogue
    }

    /// `--npc-life` / `--no-npc-life` over `self`, keeping `--no-npc-dogs` and opt-in living-NPC flags.
    pub const fn relife(self, on: bool) -> Self {
        let mut o = Self::life(on);
        o.no_dogs = self.no_dogs;
        o.behavior = self.behavior;
        o.llm_mind = self.llm_mind;
        o.live_motion = self.live_motion;
        o.voice = self.voice;
        o.realism = self.realism;
        o.stories = self.stories;
        o.raw_dialogue = self.raw_dialogue;
        o
    }

    /// The residents' dogs drawn as the skinned bulldog on a leash (eo-agents
    /// `FeedLifeConfig::skinned_dogs`): with the residents, unless `--no-npc-dogs`.
    pub const fn dogs(self) -> bool {
        self.routines && !self.no_dogs
    }
}

/// The quality tier (`--quality`); `Medium` is the default (the street look).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Quality {
    Low,
    #[default]
    Medium,
    High,
    Hyper,
}

/// What a tier sets; `None` leaves the value as it was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tier {
    pub shadow_map: Option<u32>,
    pub ssr: Option<bool>,
    pub contact_shadows: Option<bool>,
    /// `--sky-quality` (0 low, 1 the default, 2 high).
    pub sky_quality: Option<u32>,
    /// `--shadow-slope-bias` (`LookOptions::shadow_slope_bias`).
    pub shadow_slope_bias: Option<bool>,
    /// `--no-ao` (`LookOptions::ao`: the surfaces' occlusion + bounce pass), `--no-shafts`, `--no-bloom` (sky).
    pub ao: Option<bool>,
    pub shafts: Option<bool>,
    pub bloom: Option<bool>,
    /// `--grime` (`LookOptions::grime`, surface weathering: 1 high, 2 hyper).
    pub grime: Option<u8>,
    /// `--street-life` (`LookOptions::street_life`, litter, graffiti, posters: 1 high, 2 hyper).
    pub street_life: Option<u8>,
    /// `--stand-ins` (`Props2Args::stand_ins`, procedural models for absent prop GLBs).
    pub stand_ins: Option<bool>,
    /// `--surveyed-furniture` (`Props2Args::surveyed_furniture`, eo-props `furniture::surveyed_first`).
    pub surveyed_furniture: Option<bool>,
    /// `--tree-basins` (`Props2Args::tree_basins`, eo-props `basins`).
    pub tree_basins: Option<bool>,
    /// `--photo-finish` (`LookOptions::photo_finish`, the camera, the air, the lens: 1 high, 2 hyper).
    pub photo_finish: Option<u8>,
    /// `--facade-clutter` (`Args::facade_clutter`, fire escapes, awnings, signs, services: 1 high, 2 hyper).
    pub facade_clutter: Option<u8>,
    /// `--shop-light` (`SkyOptions::shop_light`, lit shop windows at night: 1 high, 2 hyper).
    pub shop_light: Option<u8>,
    /// `--car-detail` (`Args::car_detail`, far bodies and nearer full-detail cars: 1 high, 2 hyper).
    pub car_detail: Option<u8>,
    /// `--look` (`LookOptions::look`, the look profile: cinematic in high and hyper).
    pub look: Option<LookProfile>,
    /// `--water-wind-texture` (eo-render water.rs `FEAT_WIND` in `LookOptions::water_features`: high and hyper).
    pub water_wind: Option<bool>,
    /// `--water-lean` (eo-water `switches::LEAN`, left out through `LookOptions::water_parts_off` below high).
    pub water_lean: Option<bool>,
    /// `--aaa-buildings` (`LookOptions::aaa_buildings`, AAA photoreal building & skyline shaders: high and hyper).
    pub aaa_buildings: Option<u32>,
    /// `--neon-lights` (`SkyOptions::neon_lights`, real analytical neon sign lights + wet streaks: high and hyper).
    pub neon_lights: Option<bool>,
    /// `--wet-surfaces`, `--wet-relief`, `--screen-reflect`, `--lamp-streaks` (varied-roughness wet asphalt & streaks: high and hyper).
    pub wet_surfaces: Option<bool>,
    pub wet_relief: Option<bool>,
    pub screen_reflect: Option<bool>,
    pub lamp_streaks: Option<bool>,
    /// `--street-pbr` (`LookOptions::street_pbr`, physically based carriageway relief & wet rut ponding: high and hyper).
    pub street_pbr: Option<bool>,
    /// `--rear-lamps`, `--signal-spill`, `--vehicle-signal-lights` (decoupled compute vehicle taillights, brake/turn/strobe spill & signal reflections: high and hyper).
    pub rear_lamps: Option<bool>,
    pub signal_spill: Option<bool>,
    pub vehicle_signal_lights: Option<bool>,
    /// `--night-photometry`, `--lit-rooms`, `--room-depth`, `--office-floors`, `--lamp-bounce`, `--lamp-units`, `--luminaires` (alive night facades & streetlamps: high and hyper).
    pub night_photometry: Option<bool>,
    pub lit_rooms: Option<bool>,
    pub room_depth: Option<bool>,
    pub office_floors: Option<bool>,
    pub lamp_bounce: Option<bool>,
    pub lamp_units: Option<bool>,
    pub luminaires: Option<bool>,
    /// `--god-rays` (`SkyOptions::god_rays`, 3D froxel sun shafts + far shafts: high and hyper).
    pub god_rays: Option<bool>,
    /// `--marine-fog` (`SkyOptions::marine_fog`, 2D SF geographic marine layer & 16-step march: high and hyper).
    pub marine_fog: Option<bool>,
    /// Pillar 5 camera & post-processing polish (`high` and `hyper`; OFF in `low`/`medium` so `medium` stays bit-identical).
    pub tsr: Option<bool>,
    pub taa_polish: Option<bool>,
    pub rcas: Option<bool>,
    pub auto_exposure_v2: Option<bool>,
    pub dof: Option<bool>,
    pub motion_blur: Option<bool>,
    pub bloom_karis: Option<bool>,
    pub motion_vectors: Option<bool>,
    /// Native AA upgrades (#3 `16×` anisotropy, #6 analytic procedural AA; `high`/`hyper` only so `medium` stays bit-identical).
    pub aniso_16x: Option<bool>,
    pub procedural_aa: Option<bool>,
    pub lighting: LightingOptions,
}

/// Street lamps per `LightingOptions::light_shadows` step, and the most there are.
const LAMPS_PER_STEP: u32 = 16;
const MAX_LIGHT_SHADOW_STEPS: u32 = 3;
/// `--probe-grid` with no level: 1 (four probes of 128 px). The high tier
/// leaves the grid off (its cost, stage T2), so it cannot be the default.
const PROBE_GRID_BARE: u8 = 1;

impl Quality {
    pub const ALL: [Quality; 4] = [Quality::Low, Quality::Medium, Quality::High, Quality::Hyper];

    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "low" => Quality::Low,
            "medium" => Quality::Medium,
            "high" => Quality::High,
            "hyper" => Quality::Hyper,
            other => bail!("--quality low|medium|high|hyper, not {other}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Quality::Low => "low",
            Quality::Medium => "medium",
            Quality::High => "high",
            Quality::Hyper => "hyper",
        }
    }

    /// The whole-frame budget (CPU + GPU, ms at 1920 x 1080) the bench checks
    /// this tier against; `--budget-ms` overrides it.
    pub fn budget_ms(self) -> f64 {
        match self {
            Quality::Low => 8.0,
            Quality::Medium => crate::bench::FRAME_BUDGET_MS,
            Quality::High => 16.6,
            Quality::Hyper => 33.3,
        }
    }

    /// What the tier sets. The sky quality and the shadow map only where they
    /// differ from the defaults (the default sky quality is 1, the map 3072).
    pub fn tier(self) -> Tier {
        let none = Tier {
            shadow_map: None, ssr: None, contact_shadows: None, sky_quality: None, shadow_slope_bias: None,
            ao: None, shafts: None, bloom: None, grime: None, street_life: None, stand_ins: None,
            surveyed_furniture: None, tree_basins: None, photo_finish: None, facade_clutter: None,
            shop_light: None, car_detail: None, look: None, water_wind: None, water_lean: None,
            aaa_buildings: None, neon_lights: None, wet_surfaces: None, wet_relief: None,
            screen_reflect: None, lamp_streaks: None, street_pbr: None, rear_lamps: None,
            signal_spill: None, vehicle_signal_lights: None, night_photometry: None, lit_rooms: None,
            room_depth: None, office_floors: None, lamp_bounce: None, lamp_units: None, luminaires: None,
            god_rays: None, marine_fog: None,
            tsr: None, taa_polish: None, rcas: None, auto_exposure_v2: None, dof: None, motion_blur: None, bloom_karis: None, motion_vectors: None,
            aniso_16x: None, procedural_aa: None,
            lighting: LightingOptions::OFF,
        };
        let high = LightingOptions { cascade_blend: true, far_shadows: 1, ambient_volume: 1, probe_grid: 0, light_shadows: 1, light_shadow_moving: false, headlight_shadows: 2, lit_fog: 1, smooth_time: true, ground_bounce: true, ..LightingOptions::OFF };
        match self {
            Quality::Low => Tier {
                shadow_map: Some(2048), ssr: Some(false), contact_shadows: Some(false), sky_quality: Some(0),
                ao: Some(false), shafts: Some(false), bloom: Some(false), surveyed_furniture: Some(true),
                tree_basins: Some(true), tsr: Some(true), rcas: Some(true), motion_vectors: Some(true),
                aniso_16x: Some(true), procedural_aa: Some(true), ..none
            },
            // the street look, the default since the owner's approval of 2026-11-20 (citywide street audit).
            Quality::Medium => Tier { grime: Some(1), stand_ins: Some(true), surveyed_furniture: Some(true), tree_basins: Some(true), ..none },
            Quality::High => Tier {
                shadow_slope_bias: Some(true), grime: Some(1), street_life: Some(1), stand_ins: Some(true),
                surveyed_furniture: Some(true), tree_basins: Some(true), photo_finish: Some(1),
                facade_clutter: Some(1), shop_light: Some(1), car_detail: Some(1),
                look: Some(LookProfile::Cinematic), water_wind: Some(true), water_lean: Some(true),
                aaa_buildings: Some(eo_render::look::AAA_ALL), neon_lights: Some(true),
                wet_surfaces: Some(true), wet_relief: Some(true), screen_reflect: Some(true),
                lamp_streaks: Some(true), street_pbr: Some(true), rear_lamps: Some(true),
                signal_spill: Some(true), vehicle_signal_lights: Some(true),
                night_photometry: Some(true), lit_rooms: Some(true), room_depth: Some(true),
                office_floors: Some(true), lamp_bounce: Some(true), lamp_units: Some(true),
                luminaires: Some(true), god_rays: Some(true), marine_fog: Some(true),
                tsr: Some(true), taa_polish: Some(true), rcas: Some(true), auto_exposure_v2: Some(true),
                dof: Some(true), motion_blur: Some(true), bloom_karis: Some(true),
                motion_vectors: Some(true), aniso_16x: Some(true), procedural_aa: Some(true),
                lighting: high, ..none
            },
            Quality::Hyper => Tier {
                shadow_map: Some(4096),
                sky_quality: Some(2),
                shadow_slope_bias: Some(true),
                grime: Some(2),
                street_life: Some(2),
                stand_ins: Some(true),
                surveyed_furniture: Some(true),
                tree_basins: Some(true),
                photo_finish: Some(2),
                facade_clutter: Some(2),
                shop_light: Some(2),
                car_detail: Some(2),
                look: Some(LookProfile::Cinematic),
                water_wind: Some(true),
                water_lean: Some(true),
                aaa_buildings: Some(eo_render::look::AAA_ALL),
                neon_lights: Some(true),
                wet_surfaces: Some(true),
                wet_relief: Some(true),
                screen_reflect: Some(true),
                lamp_streaks: Some(true),
                street_pbr: Some(true),
                rear_lamps: Some(true),
                signal_spill: Some(true),
                vehicle_signal_lights: Some(true),
                night_photometry: Some(true),
                lit_rooms: Some(true),
                room_depth: Some(true),
                office_floors: Some(true),
                lamp_bounce: Some(true),
                lamp_units: Some(true),
                luminaires: Some(true),
                god_rays: Some(true),
                marine_fog: Some(true),
                tsr: Some(true),
                taa_polish: Some(true),
                rcas: Some(true),
                auto_exposure_v2: Some(true),
                dof: Some(true),
                motion_blur: Some(true),
                bloom_karis: Some(true),
                motion_vectors: Some(true),
                aniso_16x: Some(true),
                procedural_aa: Some(true),
                lighting: LightingOptions { far_shadows: 2, ambient_volume: 2, probe_grid: 2, light_shadows: 3, light_shadow_moving: true, headlight_shadows: 8, lit_fog: 2, ..high },
                ..none
            },
        }
    }
}

/// The quality and lighting switches as one command line gives them,
/// applied once every argument is read (`apply`).
#[derive(Clone, Debug, Default)]
pub struct Switches {
    quality: Option<Quality>,
    // the lighting switches given (each wins over the tier).
    cascade_blend: Option<bool>,
    far_shadows: Option<u8>,
    ambient_volume: Option<u8>,
    probe_grid: Option<u8>,
    light_shadows: Option<u8>,
    light_shadow_moving: Option<bool>,
    headlight_shadows: Option<u8>,
    lit_fog: Option<u8>,
    smooth_time: Option<bool>,
    ground_bounce: Option<bool>,
    ground_transport: bool,
    // the ray-traced diffuse light (`--rt-gi`, `--no-rt-gi`; no tier sets it).
    rt_gi: Option<bool>,
    // the ray-traced reflections (`--rt-reflect`, `--no-rt-reflect`; no tier sets it).
    rt_reflect: Option<bool>,
    // the multi-bounce path tracer (`--path-trace`, `--no-path-trace`; no tier sets it).
    path_trace: Option<bool>,
    // NVIDIA-style unified real-time path tracing preset (`--realtime-pt`, `--no-realtime-pt`; opt-in everywhere).
    realtime_pt: Option<bool>,
    // NVIDIA ReSTIR DI full-BRDF cluster-guided direct local-light resampling (`--pt-restir-di`, `--no-pt-restir-di`; opt-in).
    pt_restir_di: Option<bool>,
    // NVIDIA SHaRC world-space Spatial Hash Radiance Cache (`--sharc`, `--no-sharc`; opt-in).
    sharc: Option<bool>,
    // NVIDIA ReSTIR GI spatiotemporal path resampling (`--restir-gi`, `--no-restir-gi`; opt-in).
    restir_gi: Option<bool>,
    // Unified multi-bounce GGX specular path tracer + ReBLUR denoiser (`--pt-specular`, `--no-pt-specular`; opt-in).
    pt_specular: Option<bool>,
    // Unbiased 4-bounce stationary Monte Carlo reference mode (`--pt-reference`, `--no-pt-reference`; opt-in).
    pt_reference: Option<bool>,
    // the ray-traced light's refinements (`--rt-refine`, `--no-rt-refine`; no tier sets it).
    rt_refine: Option<bool>,
    // true 3D hardware ray-traced glass reflections (`--glass-rt`, `--no-glass-rt`; no tier sets it).
    glass_rt: Option<bool>,
    physical_materials: Option<bool>,
    surface_lighting: Option<bool>,
    stable_reflections: Option<bool>,
    brushed_metal: Option<bool>,
    // primary hardware ray-traced sun shadows (`--rt-shadows`, `--no-rt-shadows`; no tier sets it).
    rt_shadows: Option<bool>,
    // real per-frame `lt_frame` local lights inside `RtScene` (`--rt-local-lights`, `--no-rt-local-lights`; default true when RT is active).
    rt_local_lights: Option<bool>,
    // ReSTIR DI / MegaLights stochastic many-light shadowing (`--restir-di` / `--no-restir-di`, aliases `--megalights` / `--no-megalights`; opt-in everywhere).
    restir_di: Option<bool>,
    // Stage 2 Hybrid Interiors: Tier A real 3D rooms + Tier B dual-BC7 Cycles atlas (`--hybrid-rooms`, `--no-hybrid-rooms`; no tier sets it).
    hybrid_rooms: Option<bool>,
    // the walkable market's interior shading (`--interior-pbr`, `--no-interior-pbr`; no tier sets it).
    interior_pbr: Option<bool>,
    // multi-volume interior lighting, sealing, depth haze & local cubemap probes
    // (`--interior-volumes` / `--no-interior-volumes`; auto-enabled with `--subway`, `--supermarket`, or `--interior-pbr`).
    interior_volumes: Option<bool>,
    // realistic station human wear, worn stairs, damp reflective recesses & directional non-flat lighting
    // (`--station-patina` / `--no-station-patina`; auto-enabled with `--subway`).
    station_patina: Option<bool>,
    // (`--station-gi` / `--no-station-gi`; recursive multi-bounce SSGI inside underground stations, auto-enabled with `--station-patina`).
    station_gi: Option<bool>,
    // unified engine-wide multi-bounce SSGI (`--global-gi` / `--no-global-gi`; opt-in, off in all tiers).
    global_gi: Option<bool>,
    // unified hybrid reflections: textured SSR-first + hardware RT fallback (`--hybrid-reflect` / `--no-hybrid-reflect`; opt-in, off in all tiers).
    hybrid_reflect: Option<bool>,
    // real-time world-space cascaded DDGI multi-bounce radiance cache (`--radiance-cache` / `--no-radiance-cache`; opt-in, requires ray queries, off in all tiers).
    radiance_cache: Option<bool>,
    // Beer-Lambert RGB underwater medium attenuation for deferred GI (`--underwater-gi-atten` / `--no-underwater-gi-atten`; auto-enabled with `--radiance-cache` or `--unified-gi`, off in all tiers).
    underwater_gi_atten: Option<bool>,
    // unified deferred GI bundle (`--unified-gi` / `--no-unified-gi`; opt-in, enables `--radiance-cache` + `--underwater-gi-atten` + `--rt-local-lights` + `--hybrid-reflect` + `--rail-lighting`/`--train-platform-light` with full kill-switch override).
    unified_gi: Option<bool>,
    // Lumen-style hybrid real-time GI preset (`--realtime-gi` / `--no-realtime-gi`; on by default in `--play` / `--play-look`, opt-in on all `--quality` tiers; enables `--unified-gi` + `--rt-gi` with full kill-switch override).
    realtime_gi: Option<bool>,
    // platform/train rail lighting & doorway spill (`--rail-lighting` / `--no-rail-lighting`, aliases `--train-platform-light` / `--no-train-platform-light`; opt-in, auto-enabled by `--unified-gi` or `--ride-train`).
    rail_lighting: Option<bool>,
    // global material-class surface patina & stair wear (`--global-patina` / `--no-global-patina`; opt-in, off in all tiers).
    global_patina: Option<bool>,
    // (`--ms-ggx` / `--no-ms-ggx`, SU1) the GGX lobe's multiple-scattering term (eo-render brdf.rs; opt-in, off in all tiers).
    ms_ggx: Option<bool>,
    pbr: eo_render::brdf::PbrFeatures,
    pbr_lighting: bool,
    pbr_soft_given: bool,
    pbr_ao_off: bool,
    pbr_foliage_off: bool,
    // (`--ground-contact-blend` / `--no-ground-contact-blend`) the scanned rock's foot blended into the
    // soil or lawn it stands on (eo-render ground_contact.rs; opt-in, off in all tiers).
    ground_contact_blend: Option<bool>,
    // (`--micro-shadow` / `--no-micro-shadow`) the material's scanned occlusion narrows the key light in crevices (eo-render micro_shadow.rs; opt-in, off in all tiers).
    micro_shadow: Option<bool>,
    // (`--kit-scan-gaps` / `--no-kit-scan-gaps`, SU2) kit finishes with no scan take their kind's scan class (eo-render cc0.rs; opt-in).
    kit_scan_gaps: Option<bool>,
    subway_seen: bool,
    enterable_houses_seen: bool,
    house_interior_detail_off: bool,
    // analytical neon sign local lights & wet streaks (`--neon-lights`, `--no-neon-lights`; high and hyper).
    neon_lights: Option<bool>,
    // explicit coastal/damp wetness override 0..=1 (`--wet [0..1]`, `--no-wet`; no tier sets it).
    wet_override: Option<f32>,
    // wet asphalt, rut ponding, Hi-Z SSR, probe sky & wet rear-lamp streaks (`--wet-surfaces` group & individual kill switches; high and hyper).
    wet_surfaces: Option<bool>,
    wet_relief: Option<bool>,
    screen_reflect: Option<bool>,
    lamp_streaks: Option<bool>,
    probe_sky: Option<bool>,
    // physically based street surfaces (`--street-pbr`, `--no-street-pbr`; high and hyper).
    street_pbr: Option<bool>,
    // decoupled compute vehicle taillights/signals & traffic signal reflections (`--rear-lamps`, `--signal-spill`, `--vehicle-signal-lights`; high and hyper).
    rear_lamps: Option<bool>,
    signal_spill: Option<bool>,
    vehicle_signal_lights: Option<bool>,
    signals_given: Option<bool>,
    // alive night facade photometry & streetlamps (`--night-photometry` group & individual kill switches; high and hyper).
    night_photometry: Option<bool>,
    night_photometry_group: Option<bool>,
    lit_rooms: Option<bool>,
    room_depth: Option<bool>,
    office_floors: Option<bool>,
    lamp_bounce: Option<bool>,
    lamp_units: Option<bool>,
    luminaires: Option<bool>,
    urban_sky: Option<bool>,
    wire_light: Option<bool>,
    // volumetric fog, sun shafts, 3D froxel god rays & 2D SF marine layer (`--fog`, `--shafts`, `--god-rays`, `--marine-fog` and `--no-*` forms).
    fog: Option<bool>,
    shafts: Option<bool>,
    god_rays: Option<bool>,
    marine_fog: Option<bool>,
    // Pillar 5 camera & post-processing switches (`--taa`, `--tsr`, `--cmaa2`, `--metalfx`, `--taa-polish`, `--render-scale`/`--taau`/`--ssaa`, `--dynamic-res`/`--drs-min`, `--aniso-16x`, `--procedural-aa`, `--rcas`, `--auto-exposure-v2`, `--dof`, `--motion-blur`, `--bloom`, `--bloom-karis` and `--no-*` forms).
    taa: Option<bool>,
    tsr: Option<bool>,
    cmaa2: Option<bool>,
    metalfx: Option<bool>,
    taa_polish: Option<bool>,
    render_scale: Option<f32>,
    drs_target_fps: Option<f32>,
    drs_min_scale: Option<f32>,
    rcas: Option<bool>,
    auto_exposure_v2: Option<bool>,
    dof: Option<bool>,
    motion_blur: Option<bool>,
    bloom: Option<bool>,
    bloom_karis: Option<bool>,
    motion_vectors: Option<bool>,
    aniso_16x: Option<bool>,
    procedural_aa: Option<bool>,
    z_stabilize: Option<bool>,
    // a shadow switch a tier sets (each wins over the tier).
    shadow_slope_bias: Option<bool>,
    // surface weathering (`--grime [1|2]`, `--no-grime`; wins over the tier).
    grime: Option<u8>,
    // street life (`--street-life [1|2]`, `--no-street-life`; wins over the tier).
    street_life: Option<u8>,
    // procedural stand-ins for absent street-prop GLBs (`--stand-ins`, `--no-stand-ins`).
    stand_ins: Option<bool>,
    // the surveyed-first furniture walk (`--surveyed-furniture`, `--no-surveyed-furniture`).
    surveyed_furniture: Option<bool>,
    // the street trees' basins (`--tree-basins`, `--no-tree-basins`).
    tree_basins: Option<bool>,
    // the photographic finish (`--photo-finish [1|2]`, `--no-photo-finish`; wins over the tier).
    photo_finish: Option<u8>,
    // the facade clutter (`--facade-clutter [1|2]`, `--no-facade-clutter`; wins over the tier).
    facade_clutter: Option<u8>,
    // high-detail modular kit geometry (`--kit-detail`, `--no-kit-detail`; wins over the tier).
    kit_detail: Option<bool>,
    // vertical concrete curb edges on paved sidewalks instead of sloped verge banks (`--urban-curb-edges`, `--no-urban-curb-edges`; wins over the tier).
    urban_curb_edges: Option<bool>,
    // the lit shop windows (`--shop-light [1|2]`, `--no-shop-light`; wins over the tier).
    shop_light: Option<u8>,
    // the cars' detail (`--car-detail [1|2]`, `--no-car-detail`; wins over the tier).
    car_detail: Option<u8>,
    // the look profile (`--look default|cinematic`, `--no-look`; wins over the tier).
    look: Option<LookProfile>,
    // the sea's wind texture and lean (`--water-wind-texture`, `--water-lean` and their `--no-` forms; win over the tier).
    water_wind: Option<bool>,
    water_lean: Option<bool>,
    // AAA photoreal building & skyline shaders (`--aaa-buildings` / `--no-aaa-buildings` + per-feature bits).
    aaa_buildings: Option<u32>,
    aaa_set: u32,
    aaa_clr: u32,
    // the world switches (no tier sets them).
    structures: Option<bool>,
    tunnels: Option<bool>,
    // (`--npc-hero`, `--player-dna [preset|seed]`, `--portrait-dof`, granular `--people-*` / `--hero-probe`;
    // no quality tier sets them; `--play` / `--play-look` enables `--npc-hero` via `play::play_tier`).
    npc_hero: Option<bool>,
    npc_behavior: Option<bool>,
    npc_llm_mind: bool,
    npc_live_motion: Option<bool>,
    npc_voice: Option<bool>,
    npc_realism: Option<bool>,
    npc_stories: Option<bool>,
    npc_raw_dialogue: Option<bool>,
    carry_grip: bool,
    hero_set: u32,
    hero_clr: u32,
    portrait_dof: Option<bool>,
    player_dna: Option<(bool, Option<String>)>,
    metahuman_actor: Option<ActorSource>,
    metahuman_fit: Option<ActorSource>,
    metahuman_crowd: Option<ActorSource>,
    human_generator: Option<u64>,
    human_body: eo_agents::humans::BodyStyle,
    human_sculpt: bool,
    human_closeup: bool,
    human_skeleton: bool,
    human_motions: bool,
    resident_variants: bool,
    no_human_cache: bool,
    portrait_hair: Option<bool>,
    portrait_hair_all: Option<bool>,
    portrait_sculpt: bool,
    portrait_tint: bool,
    human_recipes: bool,
    human_proportions: bool,
    // (`--photoreal` / `--no-photoreal`; opt-in everywhere, no tier or play-look sets it)
    photoreal: Option<bool>,
    // the critic-gated lighting switches the line named (eo-ui light_switches: `--sky-transport`,
    // `--source-lighting`, ...), and of them the ones it turned on; each wins over the table's tier.
    light_given: eo_ui::light_switches::LightSet,
    light_on: eo_ui::light_switches::LightSet,
    // existing switches a tier also sets, seen on the line (the tier then leaves them).
    shadow_map_given: bool,
    ssr_given: bool,
    contact_given: bool,
    sky_quality_given: bool,
    no_sky_given: bool,
}

/// The argument after a switch as a number, if it is one (an optional value).
fn number(next: Option<&str>) -> Option<u32> {
    next.and_then(|s| s.parse::<u32>().ok())
}

/// `--flag [0..1]`: optional unit-interval float, or `default` when omitted or followed by another flag.
fn unit_float(flag: &str, next: Option<&str>, default: f32) -> Result<(f32, usize)> {
    match next {
        Some(s) if !s.starts_with("--") => match s.parse::<f32>() {
            Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => Ok((v, 1)),
            Ok(v) => bail!("{flag} takes a value in 0.0..=1.0, not {v}"),
            Err(_) => bail!("{flag} takes a value in 0.0..=1.0, not {s}"),
        },
        _ => Ok((default, 0)),
    }
}

/// `--drs-min <0.5..=1.0>`, or optional `--taau [0.5..=1.0]`.
fn scale_float(flag: &str, next: Option<&str>, default: Option<f32>) -> Result<(f32, usize)> {
    match next {
        Some(s) if !s.starts_with("--") => match s.parse::<f32>() {
            Ok(v) if v.is_finite() && (0.5..=1.0).contains(&v) => Ok((v, 1)),
            Ok(v) => bail!("{flag} takes a value in 0.5..=1.0, not {v}"),
            Err(_) => bail!("{flag} takes a value in 0.5..=1.0, not {s}"),
        },
        _ => match default {
            Some(d) => Ok((d, 0)),
            None => bail!("{flag} needs a value in 0.5..=1.0"),
        },
    }
}

/// `--render-scale <0.5..=2.0>`: internal render scale (TAAU `< 1.0` or gameplay SSAA `> 1.0`).
fn render_scale_float(flag: &str, next: Option<&str>) -> Result<(f32, usize)> {
    match next {
        Some(s) if !s.starts_with("--") => match s.parse::<f32>() {
            Ok(v) if v.is_finite() && (0.5..=2.0).contains(&v) => Ok((v, 1)),
            Ok(v) => bail!("{flag} takes a value in 0.5..=2.0, not {v}"),
            Err(_) => bail!("{flag} takes a value in 0.5..=2.0, not {s}"),
        },
        _ => bail!("{flag} needs a value in 0.5..=2.0"),
    }
}

/// `--ssaa [1.0..=2.0]`: optional gameplay SSAA supersampling scale (bare `--ssaa` defaults to `1.5`).
fn ssaa_float(flag: &str, next: Option<&str>, default: f32) -> Result<(f32, usize)> {
    match next {
        Some(s) if !s.starts_with("--") => match s.parse::<f32>() {
            Ok(v) if v.is_finite() && (1.0..=2.0).contains(&v) => Ok((v, 1)),
            Ok(v) => bail!("{flag} takes a value in 1.0..=2.0, not {v}"),
            Err(_) => bail!("{flag} takes a value in 1.0..=2.0, not {s}"),
        },
        _ => Ok((default, 0)),
    }
}

/// `--dynamic-res [fps]`: optional positive target frame rate in `20.0..=240.0` (default `60.0`).
fn drs_fps_float(flag: &str, next: Option<&str>, default: f32) -> Result<(f32, usize)> {
    match next {
        Some(s) if !s.starts_with("--") => match s.parse::<f32>() {
            Ok(v) if v.is_finite() && (20.0..=240.0).contains(&v) => Ok((v, 1)),
            Ok(v) => bail!("{flag} takes a target fps in 20.0..=240.0, not {v}"),
            Err(_) => bail!("{flag} takes a target fps in 20.0..=240.0, not {s}"),
        },
        _ => Ok((default, 0)),
    }
}

/// `--flag [1|2]`: the level given, or `default`; 0 is off. Returns (level, arguments consumed).
fn level(flag: &str, next: Option<&str>, default: u8) -> Result<(u8, usize)> {
    match number(next) {
        Some(v @ 0..=2) => Ok((v as u8, 1)),
        Some(v) => bail!("{flag} takes 1 or 2 (0 is off), not {v}"),
        None => Ok((default, 0)),
    }
}

impl Switches {
    /// Takes `flag` if it is `--quality`, a lighting switch or a world switch
    /// (`--structures`, `--tunnels` and their `--no-` forms); `next` is the
    /// argument after it, not yet consumed. Returns None when the flag is not
    /// one of these (the caller parses it), else how many of the following
    /// arguments it consumed (0 or 1). `--shadow-map`, `--no-ssr`,
    /// `--no-contact-shadows`, `--sky-quality` and `--no-sky` are noted (the
    /// tier then leaves what they set) and left to the caller.
    pub fn take(&mut self, flag: &str, next: Option<&str>) -> Result<Option<usize>> {
        use eo_render::brdf::PbrFeatures as Pbr;
        if let Some((_, consumed)) = crate::flags::parse_control(flag, next)? {
            return Ok(Some(consumed));
        }
        let (on, name) = match flag.strip_prefix("--no-") {
            Some(s) => (false, s),
            None => (true, flag.strip_prefix("--").unwrap_or("")),
        };
        if name == "pbr-lighting" {
            self.pbr_lighting = on;
            return Ok(Some(0));
        }
        if name == "soft-shadows" { self.pbr_soft_given = true; }
        if flag == "--no-ao" { self.pbr_ao_off = true; }
        if name == "foliage-light" { self.pbr_foliage_off = !on; }
        if name == "pbr-compression" {
            if on { self.pbr.0 &= !Pbr::SKIP_COMPRESSION; } else { self.pbr.0 |= Pbr::SKIP_COMPRESSION; }
            return Ok(Some(0));
        }
        if name == "pbr-maps" {
            if on { self.pbr.0 &= !Pbr::SKIP_MAPS; } else { self.pbr.0 |= Pbr::SKIP_MAPS; }
            return Ok(Some(0));
        }
        if matches!(name, "advanced-pbr" | "gltf-materials") {
            self.pbr.0 &= !(Pbr::SKIP_MAPS | Pbr::SKIP_COMPRESSION);
        }
        let bits = match name {
            "advanced-pbr" => { self.ms_ggx = Some(on); Pbr::ALL }
            "gltf-materials" => Pbr::GLTF,
            "pbr-specular" => Pbr::SPECULAR,
            "pbr-anisotropy" => Pbr::ANISOTROPY,
            "pbr-coat" => Pbr::COAT,
            "pbr-sheen" => Pbr::SHEEN,
            "pbr-transmission" => Pbr::TRANSMISSION,
            "pbr-dispersion" => Pbr::DISPERSION,
            "pbr-iridescence" => Pbr::IRIDESCENCE,
            "pbr-diffuse-transmission" => Pbr::DIFFUSE_TRANSMISSION,
            "pbr-specular-aa" => Pbr::SPECULAR_AA,
            "pbr-subsurface" => Pbr::SUBSURFACE,
            "rough-diffuse" => Pbr::ROUGH_DIFFUSE,
            _ => 0,
        };
        if bits != 0 {
            if on { self.pbr.0 |= bits; } else { self.pbr.0 &= !bits; }
            return Ok(Some(0));
        }
        // (eo-ui light_switches) a critic-gated lighting switch: noted, the last of its pair winning
        // over the table's tier wherever it stands (`apply`); every parser's own arm for it is passed by.
        if let Some((i, on)) = eo_ui::light_switches::parse_flag(flag) {
            self.light_given = self.light_given.with(i, true);
            self.light_on = self.light_on.with(i, on);
            return Ok(Some(0));
        }
        let high = Quality::High.tier().lighting;
        let taken = match flag {
            "--quality" => {
                self.quality = Some(Quality::parse(next.ok_or_else(|| anyhow!("--quality needs low|medium|high|hyper"))?)?);
                1
            }
            "--cascade-blend" | "--no-cascade-blend" => {
                self.cascade_blend = Some(flag == "--cascade-blend");
                0
            }
            "--far-shadows" => {
                let (v, n) = level(flag, next, high.far_shadows)?;
                self.far_shadows = Some(v);
                n
            }
            "--ambient-volume" => {
                let (v, n) = level(flag, next, high.ambient_volume)?;
                self.ambient_volume = Some(v);
                n
            }
            "--probe-grid" => {
                let (v, n) = level(flag, next, PROBE_GRID_BARE)?;
                self.probe_grid = Some(v);
                n
            }
            "--lit-fog" => {
                let (v, n) = level(flag, next, high.lit_fog)?;
                self.lit_fog = Some(v);
                n
            }
            "--light-shadows" => {
                // lamps, rounded up to a multiple of 16, at most 48.
                let (steps, n) = match number(next) {
                    Some(lamps) => (lamps.div_ceil(LAMPS_PER_STEP).min(MAX_LIGHT_SHADOW_STEPS) as u8, 1),
                    None => (high.light_shadows, 0),
                };
                self.light_shadows = Some(steps);
                n
            }
            "--headlight-shadows" => {
                let (v, n) = match number(next) {
                    Some(v) => (u8::try_from(v).map_err(|_| anyhow!("--headlight-shadows takes at most 255 vehicles, not {v}"))?, 1),
                    None => (high.headlight_shadows, 0),
                };
                self.headlight_shadows = Some(v);
                n
            }
            "--light-shadow-moving" | "--no-light-shadow-moving" => {
                self.light_shadow_moving = Some(flag == "--light-shadow-moving");
                0
            }
            "--smooth-time" | "--no-smooth-time" => {
                self.smooth_time = Some(flag == "--smooth-time");
                0
            }
            "--ground-transport" | "--no-ground-transport" => {
                self.ground_transport = flag == "--ground-transport";
                0
            }
            "--ground-bounce" | "--no-ground-bounce" => {
                self.ground_bounce = Some(flag == "--ground-bounce");
                0
            }
            "--rt-gi" | "--no-rt-gi" => {
                self.rt_gi = Some(flag == "--rt-gi");
                0
            }
            "--rt-reflect" | "--no-rt-reflect" => {
                self.rt_reflect = Some(flag == "--rt-reflect");
                0
            }
            "--path-trace" | "--no-path-trace" => {
                self.path_trace = Some(flag == "--path-trace");
                0
            }
            "--realtime-pt" | "--no-realtime-pt" => {
                self.realtime_pt = Some(flag == "--realtime-pt");
                0
            }
            "--pt-restir-di" | "--no-pt-restir-di" => {
                self.pt_restir_di = Some(flag == "--pt-restir-di");
                0
            }
            "--sharc" | "--no-sharc" => {
                self.sharc = Some(flag == "--sharc");
                0
            }
            "--restir-gi" | "--no-restir-gi" => {
                self.restir_gi = Some(flag == "--restir-gi");
                0
            }
            "--pt-specular" | "--no-pt-specular" => {
                self.pt_specular = Some(flag == "--pt-specular");
                0
            }
            "--pt-reference" | "--no-pt-reference" => {
                self.pt_reference = Some(flag == "--pt-reference");
                0
            }
            // (`--rt-refine`; off by default, in no tier) with `--rt-gi` or `--rt-reflect`.
            "--rt-refine" | "--no-rt-refine" => {
                self.rt_refine = Some(flag == "--rt-refine");
                0
            }
            // (`--glass-rt`; off by default, in no tier) true 3D hardware RT reflections on building glass.
            "--glass-rt" | "--no-glass-rt" => {
                self.glass_rt = Some(flag == "--glass-rt");
                0
            }
            "--physical-materials" | "--no-physical-materials" => {
                self.physical_materials = Some(flag == "--physical-materials");
                0
            }
            "--surface-lighting" | "--no-surface-lighting" => {
                self.surface_lighting = Some(flag == "--surface-lighting");
                0
            }
            "--stable-reflections" | "--no-stable-reflections" => {
                self.stable_reflections = Some(flag == "--stable-reflections");
                0
            }
            "--brushed-metal" | "--no-brushed-metal" => {
                self.brushed_metal = Some(flag == "--brushed-metal");
                0
            }
            // (`--rt-shadows`; off by default, in no tier) primary hardware RT sun shadows.
            "--rt-shadows" | "--no-rt-shadows" => {
                self.rt_shadows = Some(flag == "--rt-shadows");
                0
            }
            // (`--rt-local-lights` / `--no-rt-local-lights`; default on when RT is active) real `lt_frame` local lights inside `RtScene`.
            "--rt-local-lights" | "--no-rt-local-lights" => {
                self.rt_local_lights = Some(flag == "--rt-local-lights");
                0
            }
            // (`--restir-di` / `--no-restir-di`, aliases `--megalights` / `--no-megalights`; opt-in everywhere)
            // ReSTIR DI / MegaLights stochastic many-light RT shadowing over `RtScene`.
            "--restir-di" | "--no-restir-di" | "--megalights" | "--no-megalights" => {
                self.restir_di = Some(flag == "--restir-di" || flag == "--megalights");
                0
            }
            // (`--neon-lights` / `--no-neon-lights`; high and hyper) analytical neon sign local lights & wet streaks.
            "--neon-lights" | "--no-neon-lights" => {
                self.neon_lights = Some(flag == "--neon-lights");
                0
            }
            // (`--wet [0..1]` / `--no-wet`; no tier sets it) explicit damp/wet ground override without forcing rainfall.
            "--wet" => {
                let (v, n) = unit_float(flag, next, 0.75)?;
                self.wet_override = Some(v);
                n
            }
            "--no-wet" => {
                self.wet_override = Some(0.0);
                0
            }
            // (`--wet-surfaces` group & individual kill switches; high and hyper)
            "--wet-surfaces" | "--no-wet-surfaces" => {
                let on = flag == "--wet-surfaces";
                self.wet_surfaces = Some(on);
                self.wet_relief = Some(on);
                self.screen_reflect = Some(on);
                self.lamp_streaks = Some(on);
                self.probe_sky = Some(on);
                0
            }
            "--wet-relief" | "--no-wet-relief" => {
                self.wet_relief = Some(flag == "--wet-relief");
                0
            }
            "--screen-reflect" | "--no-screen-reflect" => {
                self.screen_reflect = Some(flag == "--screen-reflect");
                0
            }
            "--lamp-streaks" | "--no-lamp-streaks" => {
                self.lamp_streaks = Some(flag == "--lamp-streaks");
                0
            }
            "--probe-sky" | "--no-probe-sky" => {
                self.probe_sky = Some(flag == "--probe-sky");
                0
            }
            // (`--night-photometry` group & individual kill switches; high and hyper)
            "--night-photometry" | "--no-night-photometry" => {
                let on = flag == "--night-photometry";
                self.night_photometry_group = Some(on);
                self.night_photometry = Some(on);
                self.lamp_bounce = Some(on);
                self.urban_sky = Some(on);
                self.office_floors = Some(on);
                self.room_depth = Some(on);
                self.lamp_units = Some(on);
                self.luminaires = Some(on);
                self.rear_lamps = Some(on);
                self.lit_rooms = Some(on);
                self.wire_light = Some(on);
                if self.signals_given.is_none() {
                    self.signal_spill = Some(on);
                }
                0
            }
            "--lit-rooms" | "--no-lit-rooms" => {
                self.lit_rooms = Some(flag == "--lit-rooms");
                0
            }
            "--room-depth" | "--no-room-depth" => {
                self.room_depth = Some(flag == "--room-depth");
                0
            }
            "--office-floors" | "--no-office-floors" => {
                self.office_floors = Some(flag == "--office-floors");
                0
            }
            "--lamp-bounce" | "--no-lamp-bounce" => {
                self.lamp_bounce = Some(flag == "--lamp-bounce");
                0
            }
            "--lamp-units" | "--no-lamp-units" => {
                self.lamp_units = Some(flag == "--lamp-units");
                0
            }
            "--luminaires" | "--no-luminaires" => {
                self.luminaires = Some(flag == "--luminaires");
                0
            }
            "--urban-sky" | "--no-urban-sky" => {
                self.urban_sky = Some(flag == "--urban-sky");
                0
            }
            "--wire-light" | "--no-wire-light" => {
                self.wire_light = Some(flag == "--wire-light");
                0
            }
            "--rear-lamps" | "--no-rear-lamps" => {
                self.rear_lamps = Some(flag == "--rear-lamps");
                0
            }
            "--signal-spill" | "--no-signal-spill" => {
                self.signal_spill = Some(flag == "--signal-spill");
                0
            }
            "--vehicle-signal-lights" | "--no-vehicle-signal-lights" => {
                self.vehicle_signal_lights = Some(flag == "--vehicle-signal-lights");
                0
            }
            "--street-pbr" | "--no-street-pbr" => {
                self.street_pbr = Some(flag == "--street-pbr");
                return Ok(None); // caller (play.rs) may also mirror road_wear / pavement_age
            }
            "--signals" | "--no-signals" => {
                let on = flag == "--signals";
                self.signals_given = Some(on);
                self.signal_spill = Some(on);
                return Ok(None); // caller still toggles props2 signals & signal optics
            }
            "--car-signals" | "--no-car-signals" => {
                self.vehicle_signal_lights = Some(flag == "--car-signals");
                return Ok(None); // caller still sets a.look.car_signals
            }
            // (`--hybrid-rooms`; off by default, in no tier) Tier A instanced 3D rooms + Tier B dual-BC7 parallax interiors.
            "--hybrid-rooms" | "--no-hybrid-rooms" => {
                self.hybrid_rooms = Some(flag == "--hybrid-rooms");
                0
            }
            // (`--interior-pbr`; off by default, in no tier) with `--supermarket`.
            "--interior-pbr" | "--no-interior-pbr" => {
                self.interior_pbr = Some(flag == "--interior-pbr");
                0
            }
            // (`--interior-volumes` / `--no-interior-volumes`): multi-volume interior lighting, sealing,
            // depth haze & parallax local cubemap probes (auto-enabled with `--subway`, `--supermarket`,
            // or `--interior-pbr`; off by default on outdoor `medium`).
            "--interior-volumes" | "--no-interior-volumes" => {
                self.interior_volumes = Some(flag == "--interior-volumes");
                0
            }
            "--station-patina" | "--no-station-patina" => {
                self.station_patina = Some(flag == "--station-patina");
                0
            }
            "--station-gi" | "--no-station-gi" => {
                self.station_gi = Some(flag == "--station-gi");
                0
            }
            // (`--global-gi`, `--hybrid-reflect`, `--radiance-cache`, `--global-patina`):
            // opt-in unified engine-wide lighting & surface-patina switches (off in all tiers).
            "--global-gi" | "--no-global-gi" => {
                self.global_gi = Some(flag == "--global-gi");
                0
            }
            "--hybrid-reflect" | "--no-hybrid-reflect" => {
                self.hybrid_reflect = Some(flag == "--hybrid-reflect");
                0
            }
            "--radiance-cache" | "--no-radiance-cache" => {
                self.radiance_cache = Some(flag == "--radiance-cache");
                0
            }
            "--underwater-gi-atten" | "--no-underwater-gi-atten" => {
                self.underwater_gi_atten = Some(flag == "--underwater-gi-atten");
                0
            }
            "--unified-gi" | "--no-unified-gi" => {
                self.unified_gi = Some(flag == "--unified-gi");
                0
            }
            "--realtime-gi" | "--no-realtime-gi" => {
                self.realtime_gi = Some(flag == "--realtime-gi");
                0
            }
            // (`--rt-dynamic-lights` / `--no-rt-dynamic-lights`): accepted across all CLI parsers; read via eo-render's atomic/process switch.
            "--rt-dynamic-lights" | "--no-rt-dynamic-lights" => 0,
            // (`--rt-screen-trace` / `--no-rt-screen-trace`): accepted across all CLI parsers; read via eo-render's `rt_gi::rt_screen_trace_enabled()`.
            "--rt-screen-trace" | "--no-rt-screen-trace" => 0,
            "--rail-lighting" | "--no-rail-lighting" | "--train-platform-light" | "--no-train-platform-light" => {
                self.rail_lighting = Some(flag == "--rail-lighting" || flag == "--train-platform-light");
                0
            }
            "--global-patina" | "--no-global-patina" => {
                self.global_patina = Some(flag == "--global-patina");
                0
            }
            "--ms-ggx" | "--no-ms-ggx" => {
                self.ms_ggx = Some(flag == "--ms-ggx");
                0
            }
            "--ground-contact-blend" | "--no-ground-contact-blend" => {
                self.ground_contact_blend = Some(flag == "--ground-contact-blend");
                0
            }
            "--micro-shadow" | "--no-micro-shadow" => {
                self.micro_shadow = Some(flag == "--micro-shadow");
                0
            }
            "--kit-scan-gaps" | "--no-kit-scan-gaps" => {
                self.kit_scan_gaps = Some(flag == "--kit-scan-gaps");
                0
            }
            "--subway" | "--no-subway" => {
                self.subway_seen = flag == "--subway";
                return Ok(None); // caller still handles SUBWAY_SWITCHES
            }
            "--enterable-houses" | "--no-enterable-houses" => {
                self.enterable_houses_seen = flag == "--enterable-houses";
                return Ok(None); // caller still handles kit_look_switch
            }
            "--house-interior-detail" | "--no-house-interior-detail" => {
                self.house_interior_detail_off = flag == "--no-house-interior-detail";
                return Ok(None); // caller still handles kit_look_switch
            }
            "--shadow-slope-bias" | "--no-shadow-slope-bias" => {
                self.shadow_slope_bias = Some(flag == "--shadow-slope-bias");
                0
            }
            "--grime" => {
                let (v, n) = level(flag, next, Quality::High.tier().grime.unwrap_or(1))?;
                self.grime = Some(v);
                n
            }
            "--no-grime" => {
                self.grime = Some(0);
                0
            }
            "--street-life" => {
                let (v, n) = level(flag, next, Quality::High.tier().street_life.unwrap_or(1))?;
                self.street_life = Some(v);
                n
            }
            "--no-street-life" => {
                self.street_life = Some(0);
                0
            }
            "--stand-ins" | "--no-stand-ins" => {
                self.stand_ins = Some(flag == "--stand-ins");
                0
            }
            "--surveyed-furniture" | "--no-surveyed-furniture" => {
                self.surveyed_furniture = Some(flag == "--surveyed-furniture");
                0
            }
            "--tree-basins" | "--no-tree-basins" => {
                self.tree_basins = Some(flag == "--tree-basins");
                0
            }
            "--photo-finish" => {
                let (v, n) = level(flag, next, Quality::High.tier().photo_finish.unwrap_or(1))?;
                self.photo_finish = Some(v);
                n
            }
            "--no-photo-finish" => {
                self.photo_finish = Some(0);
                0
            }
            "--facade-clutter" => {
                let (v, n) = level(flag, next, Quality::High.tier().facade_clutter.unwrap_or(1))?;
                self.facade_clutter = Some(v);
                n
            }
            "--no-facade-clutter" => {
                self.facade_clutter = Some(0);
                0
            }
            "--kit-detail" | "--no-kit-detail" => {
                self.kit_detail = Some(flag == "--kit-detail");
                0
            }
            "--urban-curb-edges" | "--no-urban-curb-edges" => {
                self.urban_curb_edges = Some(flag == "--urban-curb-edges");
                0
            }
            "--shop-light" => {
                let (v, n) = level(flag, next, Quality::High.tier().shop_light.unwrap_or(1))?;
                self.shop_light = Some(v);
                n
            }
            "--no-shop-light" => {
                self.shop_light = Some(0);
                0
            }
            "--car-detail" => {
                let (v, n) = level(flag, next, Quality::High.tier().car_detail.unwrap_or(1))?;
                self.car_detail = Some(v);
                n
            }
            "--no-car-detail" => {
                self.car_detail = Some(0);
                0
            }
            "--look" => {
                let v = next.ok_or_else(|| anyhow!("--look needs default|cinematic"))?;
                self.look = Some(LookProfile::parse(v).ok_or_else(|| anyhow!("--look default|cinematic, not {v}"))?);
                1
            }
            "--no-look" => {
                self.look = Some(LookProfile::Default);
                0
            }
            "--no-far-shadows" => {
                self.far_shadows = Some(0);
                0
            }
            "--no-ambient-volume" => {
                self.ambient_volume = Some(0);
                0
            }
            "--no-probe-grid" => {
                self.probe_grid = Some(0);
                0
            }
            "--no-light-shadows" => {
                self.light_shadows = Some(0);
                0
            }
            "--no-headlight-shadows" => {
                self.headlight_shadows = Some(0);
                0
            }
            "--no-lit-fog" => {
                self.lit_fog = Some(0);
                0
            }
            // volumetric fog, sun shafts, 3D froxel god rays & 2D SF marine layer (symmetric positive & `--no-` forms across main/play/ui/net).
            "--fog" | "--no-fog" => {
                self.fog = Some(flag == "--fog");
                0
            }
            "--shafts" | "--no-shafts" => {
                self.shafts = Some(flag == "--shafts");
                0
            }
            "--god-rays" | "--no-god-rays" => {
                self.god_rays = Some(flag == "--god-rays");
                0
            }
            "--marine-fog" | "--no-marine-fog" => {
                self.marine_fog = Some(flag == "--marine-fog");
                0
            }
            // Pillar 5 camera & post-processing switches (symmetric positive & `--no-` forms across main/play/ui/net).
            "--taa" | "--no-taa" => {
                self.taa = Some(flag == "--taa");
                0
            }
            "--tsr" | "--no-tsr" => {
                self.tsr = Some(flag == "--tsr");
                0
            }
            "--cmaa2" | "--no-cmaa2" => {
                let on = flag == "--cmaa2";
                self.cmaa2 = Some(on);
                if on {
                    self.metalfx = Some(false);
                }
                0
            }
            "--metalfx" | "--no-metalfx" => {
                let on = flag == "--metalfx";
                self.metalfx = Some(on);
                if on {
                    self.cmaa2 = Some(false);
                }
                0
            }
            "--aniso-16x" | "--no-aniso-16x" => {
                self.aniso_16x = Some(flag == "--aniso-16x");
                0
            }
            "--procedural-aa" | "--no-procedural-aa" => {
                self.procedural_aa = Some(flag == "--procedural-aa");
                0
            }
            "--z-stabilize" | "--no-z-stabilize" => {
                self.z_stabilize = Some(flag == "--z-stabilize");
                0
            }
            "--taa-polish" | "--no-taa-polish" => {
                self.taa_polish = Some(flag == "--taa-polish");
                0
            }
            "--render-scale" => {
                let (v, n) = render_scale_float(flag, next)?;
                self.render_scale = Some(v);
                n
            }
            "--ssaa" => {
                let (v, n) = ssaa_float(flag, next, 1.5)?;
                self.render_scale = Some(v);
                n
            }
            "--no-ssaa" => {
                self.render_scale = Some(1.0);
                0
            }
            "--taau" => {
                let (v, n) = scale_float(flag, next, Some(0.75))?;
                self.render_scale = Some(v);
                n
            }
            "--no-taau" => {
                self.render_scale = Some(1.0);
                0
            }
            "--dynamic-res" => {
                let (v, n) = drs_fps_float(flag, next, 60.0)?;
                self.drs_target_fps = Some(v);
                n
            }
            "--no-dynamic-res" => {
                self.drs_target_fps = Some(0.0);
                0
            }
            "--drs-min" => {
                let (v, n) = scale_float(flag, next, None)?;
                self.drs_min_scale = Some(v);
                n
            }
            "--rcas" | "--no-rcas" => {
                self.rcas = Some(flag == "--rcas");
                0
            }
            "--auto-exposure-v2" | "--no-auto-exposure-v2" => {
                self.auto_exposure_v2 = Some(flag == "--auto-exposure-v2");
                0
            }
            "--dof" | "--no-dof" => {
                self.dof = Some(flag == "--dof");
                0
            }
            "--motion-blur" | "--no-motion-blur" => {
                self.motion_blur = Some(flag == "--motion-blur");
                0
            }
            "--bloom" | "--no-bloom" => {
                self.bloom = Some(flag == "--bloom");
                0
            }
            "--bloom-karis" | "--no-bloom-karis" => {
                self.bloom_karis = Some(flag == "--bloom-karis");
                0
            }
            "--motion-vectors" | "--no-motion-vectors" => {
                self.motion_vectors = Some(flag == "--motion-vectors");
                0
            }
            // the sea's wind texture and lean: a `--no-` form wins wherever it stands
            // (`--no-water-lean` is also read by eo-water itself, `switches`)
            "--water-detail" => {
                self.water_wind = Some(true);
                self.water_lean = Some(true);
                0
            }
            "--no-water-detail" => {
                self.water_wind = Some(false);
                self.water_lean = Some(false);
                0
            }
            "--street-trees" => {
                self.tree_basins = Some(true);
                return Ok(None);
            }
            "--no-street-trees" => {
                self.tree_basins = Some(false);
                return Ok(None);
            }
            "--water-wind-texture" => {
                self.water_wind = Some(self.water_wind != Some(false));
                0
            }
            "--no-water-wind-texture" => {
                self.water_wind = Some(false);
                0
            }
            "--water-lean" => {
                self.water_lean = Some(self.water_lean != Some(false));
                0
            }
            "--no-water-lean" => {
                self.water_lean = Some(false);
                0
            }
            "--aaa-buildings" => {
                self.aaa_buildings = Some(eo_render::look::AAA_ALL);
                self.aaa_set = 0;
                self.aaa_clr = 0;
                0
            }
            "--no-aaa-buildings" => {
                self.aaa_buildings = Some(0);
                self.aaa_set = 0;
                self.aaa_clr = 0;
                0
            }
            "--skyline-brdf" | "--no-skyline-brdf"
            | "--building-clouds" | "--no-building-clouds"
            | "--skyline-bounce" | "--no-skyline-bounce"
            | "--skyline-aerial" | "--no-skyline-aerial"
            | "--skyline-detail" | "--no-skyline-detail"
            | "--skyline-field" | "--no-skyline-field"
            | "--shade-fill" | "--no-shade-fill"
            | "--night-indigo" | "--no-night-indigo"
            | "--leaf-tint" | "--no-leaf-tint"
            | "--leaf-sky-wrap" | "--no-leaf-sky-wrap"
            | "--leaf-palette" | "--no-leaf-palette" => {
                let (bit, on) = match flag {
                    "--leaf-tint" => (eo_render::look::AAA_LEAF_TINT, true),
                    "--no-leaf-tint" => (eo_render::look::AAA_LEAF_TINT, false),
                    "--leaf-sky-wrap" => (eo_render::look::AAA_LEAF_SKY_WRAP, true),
                    "--no-leaf-sky-wrap" => (eo_render::look::AAA_LEAF_SKY_WRAP, false),
                    "--leaf-palette" => (eo_render::look::AAA_LEAF_PALETTE, true),
                    "--no-leaf-palette" => (eo_render::look::AAA_LEAF_PALETTE, false),
                    "--shade-fill" => (eo_render::look::AAA_SHADE_FILL, true),
                    "--no-shade-fill" => (eo_render::look::AAA_SHADE_FILL, false),
                    "--night-indigo" => (eo_render::look::AAA_NIGHT_INDIGO, true),
                    "--no-night-indigo" => (eo_render::look::AAA_NIGHT_INDIGO, false),
                    // (the shade fill and the night indigo were part of the BRDF's block: with it, as before)
                    "--skyline-brdf" => (eo_render::look::AAA_BRDF | eo_render::look::AAA_SHADE_FILL | eo_render::look::AAA_NIGHT_INDIGO, true),
                    "--no-skyline-brdf" => (eo_render::look::AAA_BRDF, false),
                    "--building-clouds" => (eo_render::look::AAA_CLOUD_REFL, true),
                    "--no-building-clouds" => (eo_render::look::AAA_CLOUD_REFL, false),
                    "--skyline-bounce" => (eo_render::look::AAA_BOUNCE, true),
                    "--no-skyline-bounce" => (eo_render::look::AAA_BOUNCE, false),
                    "--skyline-aerial" => (eo_render::look::AAA_AERIAL, true),
                    "--no-skyline-aerial" => (eo_render::look::AAA_AERIAL, false),
                    // (the leaves' tint and sky wrap were part of the detail's blocks: with it, as before; the palette is its own, off by default)
                    "--skyline-detail" => (eo_render::look::AAA_DETAIL | eo_render::look::AAA_LEAF_TINT | eo_render::look::AAA_LEAF_SKY_WRAP, true),
                    "--no-skyline-detail" => (eo_render::look::AAA_DETAIL, false),
                    "--skyline-field" => (eo_render::look::AAA_SKYLINE_FIELD, true),
                    _ => (eo_render::look::AAA_SKYLINE_FIELD, false),
                };
                if on {
                    self.aaa_set |= bit;
                    self.aaa_clr &= !bit;
                } else {
                    self.aaa_clr |= bit;
                    self.aaa_set &= !bit;
                }
                0
            }
            "--structures" | "--no-structures" => {
                self.structures = Some(flag == "--structures");
                0
            }
            "--tunnels" | "--no-tunnels" => {
                self.tunnels = Some(flag == "--tunnels");
                0
            }
            "--metahuman-actor" | "--metahuman-fit" | "--metahuman-crowd" => {
                let target = match flag {
                    "--metahuman-fit" => &mut self.metahuman_fit,
                    "--metahuman-crowd" => &mut self.metahuman_crowd,
                    _ => &mut self.metahuman_actor,
                };
                if let Some(path) = next.filter(|s| !s.starts_with("--")) {
                    if path.trim().is_empty() {
                        bail!("{flag} expects a nonempty directory");
                    }
                    *target = Some(ActorSource::Directory(path.into()));
                    1
                } else {
                    *target = Some(ActorSource::External);
                    0
                }
            }
            "--no-metahuman-fit" => {
                self.metahuman_fit = None;
                0
            }
            "--no-metahuman-crowd" => {
                self.metahuman_crowd = None;
                0
            }
            "--no-metahuman-actor" => {
                self.metahuman_actor = None;
                self.metahuman_fit = None;
                0
            }
            "--human-generator" => {
                if let Some(v) = next.filter(|s| !s.starts_with("--")) {
                    self.human_generator = Some(v.parse().map_err(|_| anyhow!("--human-generator expects an unsigned integer seed"))?);
                    1
                } else {
                    self.human_generator = Some(42);
                    0
                }
            }
            "--no-human-generator" => {
                self.human_generator = None;
                0
            }
            "--human-body" | "--no-human-body" | "--human-training" | "--no-human-training" => {
                use eo_agents::humans::BodyStyle;
                self.human_body = match flag {
                    "--human-training" => BodyStyle::Training,
                    "--no-human-body" => BodyStyle::Original,
                    "--no-human-training" if self.human_body != BodyStyle::Training => self.human_body,
                    _ => BodyStyle::Fitted,
                };
                0
            }
            "--human-closeup" | "--no-human-closeup" => {
                self.human_closeup = flag == "--human-closeup";
                0
            }
            "--human-sculpt" | "--no-human-sculpt" => {
                self.human_sculpt = flag == "--human-sculpt";
                0
            }
            "--resident-variants" | "--no-resident-variants" => {
                self.resident_variants = flag == "--resident-variants";
                0
            }
            "--human-motions" | "--no-human-motions" => {
                self.human_motions = flag == "--human-motions";
                0
            }
            "--shared-skeleton" | "--no-shared-skeleton" => {
                self.human_skeleton = flag == "--shared-skeleton";
                0
            }
            "--human-proportions" | "--no-human-proportions" => {
                self.human_proportions = flag == "--human-proportions";
                0
            }
            "--human-recipes" | "--no-human-recipes" => {
                self.human_recipes = flag == "--human-recipes";
                0
            }
            "--portrait-sculpt" | "--no-portrait-sculpt" => {
                self.portrait_sculpt = flag == "--portrait-sculpt";
                0
            }
            "--portrait-tint" | "--no-portrait-tint" => {
                self.portrait_tint = flag == "--portrait-tint";
                0
            }
            "--portrait-hair-all" | "--no-portrait-hair-all" => {
                self.portrait_hair_all = Some(flag == "--portrait-hair-all");
                0
            }
            "--portrait-hair" | "--no-portrait-hair" => {
                self.portrait_hair = Some(flag == "--portrait-hair");
                0
            }
            "--no-human-generator-cache" => {
                self.no_human_cache = true;
                0
            }
            "--npc-carry-grip" | "--no-npc-carry-grip" => {
                self.carry_grip = flag == "--npc-carry-grip";
                0
            }
            "--npc-living" | "--no-npc-living" => {
                let on = flag == "--npc-living";
                self.npc_behavior = Some(on);
                self.npc_live_motion = Some(on);
                self.npc_voice = Some(on);
                self.npc_realism = Some(on);
                self.npc_stories = Some(on);
                0
            }
            "--npc-llm-mind" | "--no-npc-llm-mind" => {
                self.npc_llm_mind = flag == "--npc-llm-mind";
                0
            }
            "--npc-behavior" | "--no-npc-behavior" => {
                self.npc_behavior = Some(flag == "--npc-behavior");
                0
            }
            "--npc-live-motion" | "--no-npc-live-motion" => {
                self.npc_live_motion = Some(flag == "--npc-live-motion");
                0
            }
            "--npc-voice" | "--no-npc-voice" => {
                self.npc_voice = Some(flag == "--npc-voice");
                0
            }
            "--npc-realism" | "--no-npc-realism" => {
                self.npc_realism = Some(flag == "--npc-realism");
                0
            }
            "--npc-stories" | "--no-npc-stories" => {
                self.npc_stories = Some(flag == "--npc-stories");
                0
            }
            "--npc-raw-dialogue" | "--no-npc-raw-dialogue" => {
                self.npc_raw_dialogue = Some(flag == "--npc-raw-dialogue");
                0
            }
            "--npc-hero" | "--no-npc-hero" => {
                self.npc_hero = Some(flag == "--npc-hero");
                self.hero_set = 0;
                self.hero_clr = 0;
                0
            }
            "--people-live-pose" | "--no-people-live-pose"
            | "--people-hd-head" | "--no-people-hd-head"
            | "--people-inset-shadows" | "--no-people-inset-shadows"
            | "--people-morphs" | "--no-people-morphs"
            | "--people-sss" | "--no-people-sss"
            | "--people-eyes" | "--no-people-eyes"
            | "--people-eye-chart" | "--no-people-eye-chart"
            | "--people-wardrobe" | "--no-people-wardrobe"
            | "--people-portrait" | "--no-people-portrait"
            | "--people-hair-hq" | "--no-people-hair-hq"
            | "--strand-hair" | "--no-strand-hair"
            | "--strand-depth-order" | "--no-strand-depth-order"
            | "--people-hero-cast" | "--no-people-hero-cast"
            | "--people-wrinkles" | "--no-people-wrinkles"
            | "--people-fur" | "--no-people-fur"
            | "--hero-probe" | "--no-hero-probe" => {
                let (bit, on) = match flag {
                    "--people-live-pose" => (NPC_LIVE_POSE, true),
                    "--no-people-live-pose" => (NPC_LIVE_POSE, false),
                    "--people-hd-head" => (NPC_HD_HEAD, true),
                    "--people-inset-shadows" => (NPC_INSET_SHADOWS, true),
                    "--no-people-inset-shadows" => (NPC_INSET_SHADOWS, false),
                    "--no-people-hd-head" => (NPC_HD_HEAD, false),
                    "--people-morphs" => (NPC_MORPHS, true),
                    "--no-people-morphs" => (NPC_MORPHS, false),
                    "--people-sss" => (NPC_SSS, true),
                    "--no-people-sss" => (NPC_SSS, false),
                    "--people-eyes" => (NPC_EYES, true),
                    "--no-people-eyes" => (NPC_EYES, false),
                    "--people-portrait" => (NPC_PEOPLE_PORTRAIT, true),
                    "--no-people-portrait" => (NPC_PEOPLE_PORTRAIT, false),
                    "--people-wardrobe" => (NPC_PEOPLE_WARDROBE, true),
                    "--no-people-wardrobe" => (NPC_PEOPLE_WARDROBE, false),
                    "--people-eye-chart" => (NPC_EYE_CHART, true),
                    "--no-people-eye-chart" => (NPC_EYE_CHART, false),
                    "--strand-hair" => (NPC_STRAND_HAIR, true),
                    "--no-strand-hair" => (NPC_STRAND_HAIR, false),
                    "--strand-depth-order" => (NPC_STRAND_DEPTH_ORDER, true),
                    "--no-strand-depth-order" => (NPC_STRAND_DEPTH_ORDER, false),
                    "--people-hair-hq" => (NPC_HAIR_HQ, true),
                    "--no-people-hair-hq" => (NPC_HAIR_HQ, false),
                    "--people-hero-cast" => (NPC_HERO_CAST, true),
                    "--no-people-hero-cast" => (NPC_HERO_CAST, false),
                    "--people-wrinkles" => (NPC_WRINKLES, true),
                    "--no-people-wrinkles" => (NPC_WRINKLES, false),
                    "--people-fur" => (NPC_FUR, true),
                    "--no-people-fur" => (NPC_FUR, false),
                    "--hero-probe" => (NPC_HERO_PROBE, true),
                    _ => (NPC_HERO_PROBE, false),
                };
                if on {
                    self.hero_set |= bit;
                    self.hero_clr &= !bit;
                } else {
                    self.hero_clr |= bit;
                    self.hero_set &= !bit;
                }
                0
            }
            "--portrait-dof" | "--no-portrait-dof" => {
                self.portrait_dof = Some(flag == "--portrait-dof");
                0
            }
            // an optional identity: a preset's name or index, or a seed (decimal or 0x hex).
            "--player-dna" => match next.filter(|v| !v.is_empty() && !v.starts_with("--")) {
                Some(v) => {
                    self.player_dna = Some((true, Some(v.to_string())));
                    1
                }
                None => {
                    self.player_dna = Some((true, None));
                    0
                }
            },
            "--no-player-dna" => {
                self.player_dna = Some((false, None));
                0
            }
            "--photoreal" | "--no-photoreal" => {
                self.photoreal = Some(flag == "--photoreal");
                0
            }
            // what a tier also sets: noted, parsed by the caller.
            "--shadow-map" => {
                self.shadow_map_given = true;
                return Ok(None);
            }
            "--no-ssr" => {
                self.ssr_given = true;
                return Ok(None);
            }
            "--no-contact-shadows" => {
                self.contact_given = true;
                return Ok(None);
            }
            "--sky-quality" => {
                self.sky_quality_given = true;
                return Ok(None);
            }
            "--no-sky" => {
                (self.ssr_given, self.contact_given, self.sky_quality_given, self.no_sky_given) = (true, true, true, true);
                (self.fog, self.shafts, self.god_rays, self.marine_fog) = (None, None, None, None);
                (self.taa, self.tsr, self.cmaa2, self.metalfx, self.taa_polish, self.render_scale, self.drs_target_fps, self.drs_min_scale, self.rcas, self.auto_exposure_v2, self.dof, self.motion_blur, self.bloom, self.bloom_karis, self.motion_vectors) =
                    (None, None, None, None, None, None, None, None, None, None, None, None, None, None, None);
                return Ok(None);
            }
            _ => return Ok(None),
        };
        Ok(Some(taken))
    }

    /// The tier, then the lighting switches given over it, into `a`.
    pub fn apply(&self, a: &mut Args) {
        let q = self.quality.unwrap_or_default();
        let t = q.tier();
        a.quality = q;
        if let Some(v) = self.physical_materials {
            a.look.physical_materials = v;
        }
        if let Some(v) = self.surface_lighting {
            a.look.surface_lighting = Some(v);
        }
        if let Some(v) = self.stable_reflections {
            a.look.stable_reflections = v;
        }
        if let Some(v) = self.brushed_metal {
            a.look.brushed_metal = v;
        }
        if let Some(v) = t.shadow_map.filter(|_| !self.shadow_map_given) {
            a.look.shadow_map = v;
        }
        if let Some(v) = t.ssr.filter(|_| !self.ssr_given) {
            a.look.sky.ssr = v;
        }
        if let Some(v) = t.contact_shadows.filter(|_| !self.contact_given) {
            a.look.sky.contact = v;
        }
        if let Some(v) = t.sky_quality.filter(|_| !self.sky_quality_given) {
            a.look.sky.quality = v;
        }
        if let Some(v) = t.ao {
            a.look.ao = v;
        }
        if let Some(v) = self.fog {
            a.look.sky.fog = v;
        }
        if let Some(v) = self.shafts.or(t.shafts) {
            a.look.sky.shafts = v;
        }
        if let Some(v) = self.bloom.or(t.bloom.filter(|_| !self.no_sky_given)) {
            a.look.sky.bloom = v;
        }
        if let Some(v) = self.shadow_slope_bias.or(t.shadow_slope_bias) {
            a.look.shadow_slope_bias = v;
        }
        if let Some(v) = self.grime.or(t.grime) {
            a.look.grime = v;
        }
        if let Some(v) = self.street_life.or(t.street_life) {
            a.look.street_life = v;
        }
        if let Some(v) = self.stand_ins.or(t.stand_ins) {
            a.props2.stand_ins = v;
        }
        if let Some(v) = self.surveyed_furniture.or(t.surveyed_furniture) {
            a.props2.surveyed_furniture = v;
        }
        if let Some(v) = self.tree_basins.or(t.tree_basins) {
            a.props2.tree_basins = v;
        }
        if let Some(v) = self.photo_finish.or(t.photo_finish) {
            a.look.photo_finish = v;
        }
        if let Some(v) = self.facade_clutter.or(t.facade_clutter) {
            a.facade_clutter = v;
        }
        a.kit_detail = self.kit_detail.unwrap_or(matches!(q, Quality::High | Quality::Hyper));
        a.urban_curb_edges = self.urban_curb_edges.unwrap_or(matches!(q, Quality::High | Quality::Hyper));
        if let Some(v) = self.shop_light.or(t.shop_light) {
            a.look.sky.shop_light = v;
        }
        if let Some(v) = self.car_detail.or(t.car_detail) {
            a.car_detail = v;
        }
        if let Some(v) = self.look.or(t.look) {
            // the profile and the sky's copy of it (the sky passes read `SkyOptions` alone).
            a.look.look = v;
            a.look.sky.cinematic = v.is_cinematic();
        }
        // the sea's wind texture and lean: off below high unless given (each compiled out of the water's shaders when off).
        if self.water_wind.or(t.water_wind).unwrap_or(false) {
            a.look.water_features |= eo_render::water::FEAT_WIND;
        } else {
            a.look.water_features &= !eo_render::water::FEAT_WIND;
        }
        a.look.water_parts_off = if self.water_lean.or(t.water_lean).unwrap_or(false) { 0 } else { eo_water::switches::LEAN };
        let aaa = (self.aaa_buildings.or(t.aaa_buildings).unwrap_or(0) | self.aaa_set) & !self.aaa_clr;
        a.look.aaa_buildings = aaa;
        a.look.sky.aaa_aerial = (aaa & eo_render::look::AAA_AERIAL) != 0;
        let mut l = t.lighting;
        if self.pbr_lighting {
            l.ambient_volume = l.ambient_volume.max(1);
            if !self.no_sky_given { l.lit_fog = l.lit_fog.max(1); }
        }
        let given = |v: &mut u8, s: Option<u8>| *v = s.unwrap_or(*v);
        let given_b = |v: &mut bool, s: Option<bool>| *v = s.unwrap_or(*v);
        given_b(&mut l.cascade_blend, self.cascade_blend);
        given(&mut l.far_shadows, self.far_shadows);
        if self.ground_transport && self.ground_bounce != Some(false) {
            l.ambient_volume = l.ambient_volume.max(1);
        }
        given(&mut l.ambient_volume, self.ambient_volume);
        given(&mut l.probe_grid, self.probe_grid);
        given(&mut l.light_shadows, self.light_shadows);
        given_b(&mut l.light_shadow_moving, self.light_shadow_moving);
        given(&mut l.headlight_shadows, self.headlight_shadows);
        given(&mut l.lit_fog, self.lit_fog);
        given_b(&mut l.smooth_time, self.smooth_time);
        let realtime_gi = self.realtime_gi.unwrap_or(false);
        let realtime_pt = self.realtime_pt.unwrap_or(false);
        let pt_ref = self.pt_reference.unwrap_or(false);
        let pt_bundle = realtime_pt || pt_ref;
        given_b(&mut l.rt_gi, self.rt_gi.or(realtime_gi.then_some(true)));
        given_b(&mut l.rt_reflect, self.rt_reflect);
        given_b(&mut l.path_trace, self.path_trace.or(pt_bundle.then_some(true)));
        given_b(&mut l.pt_restir_di, self.pt_restir_di.or(pt_bundle.then_some(true)));
        given_b(&mut l.sharc, self.sharc.or(realtime_pt.then_some(true)));
        given_b(&mut l.restir_gi, self.restir_gi.or(realtime_pt.then_some(true)));
        given_b(&mut l.pt_specular, self.pt_specular.or(pt_bundle.then_some(true)));
        given_b(&mut l.pt_reference, self.pt_reference);
        // the ground bounce lives in the ambient volume: on with it unless `--no-ground-bounce`, never without it.
        l.ground_bounce = l.ambient_volume > 0 && self.ground_bounce.unwrap_or(true);
        a.look.lighting = l;
        // (`--rt-refine`, `--glass-rt`, `--interior-pbr`) as given: no tier sets them (off by default).
        if let Some(v) = self.rt_refine.or(pt_bundle.then_some(true)) {
            a.look.rt_refine = v;
        }
        if let Some(v) = self.glass_rt {
            a.look.glass_rt = v;
            if v {
                if self.rt_reflect.is_none() {
                    a.look.lighting.rt_reflect = true;
                }
                if self.rt_refine.is_none() {
                    a.look.rt_refine = true;
                }
                a.look.unified_reflect = true;
                a.look.window_sunlight = true;
            }
        }
        if let Some(v) = self.rt_shadows.or(pt_bundle.then_some(true)) {
            a.look.rt_shadows = v;
        }
        if let Some(v) = self.rt_local_lights.or(pt_bundle.then_some(true)) {
            a.look.rt_local_lights = v;
        }
        if let Some(v) = self.restir_di {
            a.look.restir_di = v;
            if v && self.rt_local_lights.is_none() {
                a.look.rt_local_lights = true;
            }
        }
        if let Some(v) = self.street_pbr.or(t.street_pbr) {
            a.look.street_pbr = v;
        }
        let sky_t = |v: Option<bool>| v.filter(|_| !self.no_sky_given);
        if let Some(v) = self.neon_lights.or(sky_t(t.neon_lights)) {
            a.look.sky.neon_lights = v;
        }
        if let Some(v) = self.wet_override {
            a.look.sky.wet_override = Some(v);
            a.look.sky.wet = v > 0.0;
        }
        if let Some(v) = self.wet_surfaces.or(sky_t(t.wet_surfaces)) {
            a.look.sky.wet_surfaces = v;
        }
        if let Some(v) = self.wet_relief.or(sky_t(t.wet_relief)) {
            a.look.sky.wet_relief = v && a.look.sky.wet_surfaces;
        }
        if let Some(v) = self.screen_reflect.or(sky_t(t.screen_reflect)) {
            a.look.sky.screen_reflect = v;
        }
        if let Some(v) = self.lamp_streaks.or(sky_t(t.lamp_streaks)) {
            a.look.sky.lamp_streaks = v;
        }
        if let Some(v) = self.probe_sky {
            a.look.sky.probe_sky = v && a.look.lighting.probe_grid > 0;
        }
        if let Some(v) = self.rear_lamps.or(sky_t(t.rear_lamps)) {
            a.look.sky.rear_lamps = v;
        }
        if let Some(v) = self.signal_spill.or(sky_t(t.signal_spill)) {
            a.look.sky.signal_spill = v;
        }
        if let Some(v) = self.vehicle_signal_lights.or(sky_t(t.vehicle_signal_lights)) {
            a.look.sky.vehicle_signal_lights = v;
        }
        if let Some(v) = self.night_photometry.or(sky_t(t.night_photometry)) {
            a.look.sky.night_photometry = v;
        }
        if let Some(v) = self.lit_rooms.or(sky_t(t.lit_rooms)) {
            a.look.sky.lit_rooms = v;
        }
        if let Some(v) = self.room_depth.or(sky_t(t.room_depth)) {
            a.look.sky.room_depth = v;
        }
        if let Some(v) = self.office_floors.or(sky_t(t.office_floors)) {
            a.look.sky.office_floors = v;
        }
        if let Some(v) = self.lamp_bounce.or(sky_t(t.lamp_bounce)) {
            a.look.sky.lamp_bounce = v;
        }
        if let Some(v) = self.lamp_units.or(sky_t(t.lamp_units)) {
            a.look.sky.lamp_units = v;
        }
        if let Some(v) = self.luminaires.or(sky_t(t.luminaires)) {
            a.look.sky.luminaires = v;
            a.props2.luminaires = v;
        }
        if let Some(v) = self.urban_sky {
            a.look.sky.urban_sky = v;
        }
        if let Some(v) = self.wire_light {
            a.look.sky.wire_light = v;
        }
        if let Some(v) = self.god_rays.or(sky_t(t.god_rays)) {
            a.look.sky.god_rays = v;
        }
        if let Some(v) = self.marine_fog.or(sky_t(t.marine_fog)) {
            a.look.sky.marine_fog = v;
        }
        if let Some(v) = self.taa {
            a.look.sky.taa = v;
        }
        if let Some(v) = self.tsr.or(sky_t(t.tsr)) {
            a.look.sky.tsr = v;
        }
        if let Some(v) = self.cmaa2 {
            a.look.sky.cmaa2 = v;
        }
        if let Some(v) = self.metalfx {
            a.look.sky.metalfx = v;
        }
        if a.look.sky.metalfx {
            a.look.sky.taa = true;
            a.look.sky.tsr = false;
            a.look.sky.cmaa2 = false;
        } else if a.look.sky.cmaa2 && self.taa.is_none() && self.tsr.is_none() {
            a.look.sky.taa = false;
            a.look.sky.tsr = false;
        }
        if let Some(v) = self.aniso_16x.or(t.aniso_16x) {
            a.look.aniso_16x = v;
        }
        if let Some(v) = self.procedural_aa.or(t.procedural_aa) {
            a.look.procedural_aa = v;
        }
        if let Some(v) = self.z_stabilize {
            a.look.z_stabilize = v;
        }
        if let Some(v) = self.taa_polish.or(sky_t(t.taa_polish)) {
            a.look.sky.taa_polish = v;
        } else if a.look.sky.metalfx {
            a.look.sky.taa_polish = true;
        }
        if let Some(v) = self.render_scale {
            a.look.sky.render_scale = v;
        }
        if let Some(v) = self.drs_target_fps {
            a.look.sky.drs_target_fps = v;
        }
        if let Some(v) = self.drs_min_scale {
            a.look.sky.drs_min_scale = v;
        }
        if let Some(v) = self.rcas.or(sky_t(t.rcas)) {
            a.look.sky.rcas = v;
        }
        if let Some(v) = self.auto_exposure_v2.or(sky_t(t.auto_exposure_v2)) {
            a.look.sky.auto_exposure_v2 = v;
        }
        if let Some(v) = self.dof.or(sky_t(t.dof)) {
            a.look.sky.dof = v;
        }
        if let Some(v) = self.motion_blur.or(sky_t(t.motion_blur)) {
            a.look.sky.motion_blur = v;
        }
        if let Some(v) = self.bloom_karis.or(sky_t(t.bloom_karis)) {
            a.look.sky.bloom_karis = v;
        }
        if let Some(v) = self.motion_vectors.or(sky_t(t.motion_vectors)) {
            a.look.sky.motion_vectors = v;
        } else if a.look.sky.metalfx {
            a.look.sky.motion_vectors = true;
        }
        if let Some(on) = self.night_photometry_group {
            eo_render::sky::set_headlamp_stray(on);
        }
        if let Some(v) = self.hybrid_rooms {
            a.look.hybrid_rooms = v;
            if v {
                a.look.window_sunlight = true;
            }
        }
        if let Some(v) = self.interior_pbr {
            a.look.interior_pbr = v;
        }
        // (`--interior-volumes` / `--no-interior-volumes`): auto-enabled when `--subway`, `--supermarket`,
        // `--enterable-houses` (with `--house-interior-detail`), or `--interior-pbr` is active unless explicitly
        // overridden; default outdoor `medium` stays untouched.
        let enterable_detail = self.enterable_houses_seen && !self.house_interior_detail_off;
        a.look.interior_volumes = self.interior_volumes.unwrap_or(self.subway_seen || enterable_detail || a.supermarket || a.look.interior_pbr);
        if let Some(v) = self.photoreal {
            a.look.photoreal = v;
        }
        // (`--station-patina` / `--no-station-patina`): auto-enabled when `--subway` is active unless
        // explicitly overridden; default outdoor `medium` stays untouched.
        a.look.station_patina = self.station_patina.unwrap_or(self.subway_seen);
        // (`--station-gi` / `--no-station-gi`): recursive temporal multi-bounce SSGI inside
        // underground station interior volumes; auto-enabled with `--station-patina`, off outdoors.
        a.look.station_gi = self.station_gi.unwrap_or(a.look.station_patina);
        // (`--global-gi`, `--global-patina`): opt-in everywhere; (`--realtime-gi` -> `--unified-gi` + `--rt-gi`):
        // off on all `--quality` tiers, enabled by default in `--play` / `--play-look` via `play::play_tier`.
        a.look.global_gi = self.global_gi.unwrap_or(false);
        let realtime_gi = self.realtime_gi.unwrap_or(false);
        let unified_gi = self.unified_gi.unwrap_or(realtime_gi);
        a.look.hybrid_reflect = self.hybrid_reflect.unwrap_or(unified_gi);
        a.look.radiance_cache = self.radiance_cache.unwrap_or(unified_gi);
        a.look.underwater_gi_atten = self.underwater_gi_atten.unwrap_or(a.look.radiance_cache);
        if unified_gi && self.rt_local_lights.is_none() {
            a.look.rt_local_lights = true;
        }
        a.look.rail_lighting = self.rail_lighting.unwrap_or(unified_gi || a.look.rail_lighting);
        a.look.global_patina = self.global_patina.unwrap_or(false);
        a.look.pbr = self.pbr;
        if self.pbr_lighting {
            a.look.pbr.0 |= eo_render::brdf::PbrFeatures::LIGHTING;
            if !self.pbr_ao_off { a.look.ao = true; }
            if !self.pbr_foliage_off { a.look.nature |= eo_render::look::NATURE_FOLIAGE; }
            a.look.ao_albedo = a.look.ao;
            if !self.pbr_soft_given { a.look.soft_shadows = true; }
            if !self.contact_given { a.look.sky.contact = true; }
            if !self.no_sky_given {
                a.look.sky.god_rays = self.god_rays.unwrap_or(true);
                a.look.sky.lamp_bounce = self.lamp_bounce.unwrap_or(true);
            }
        }
        a.look.ms_ggx = self.ms_ggx.unwrap_or(false); // (`--ms-ggx`) opt-in on every tier and the play look
        a.look.ground_contact_blend = self.ground_contact_blend.unwrap_or(false); // (`--ground-contact-blend`) opt-in on every tier and the play look
        a.look.micro_shadow = self.micro_shadow.unwrap_or(false); // (`--micro-shadow`) opt-in on every tier and the play look
        a.look.kit_scan_gaps = self.kit_scan_gaps.unwrap_or(false); // (`--kit-scan-gaps`) opt-in on every tier and the play look
        a.structures = self.structures.unwrap_or(false).then(|| eo_structures::StructureOptions { tunnels: self.tunnels.unwrap_or(false) });
        // (`--npc-hero`, `--player-dna`, `--portrait-dof`, granular `--people-*` / `--hero-probe`)
        // over whatever `--npc-life` set; no quality tier sets them (`--play` / `--play-look`
        // enables `--npc-hero` via `play::play_tier`). Portrait focus needs a hero to focus on.
        let dna = self.player_dna.as_ref().is_some_and(|(on, _)| *on);
        let base_hero = if self.npc_hero.unwrap_or(false) { NPC_HERO_MASK } else { 0 };
        let hero = ((base_hero | self.hero_set) & !self.hero_clr) | if dna { NPC_PLAYER_DNA_MASK & !self.hero_clr } else { 0 };
        // Strand jobs need the live head and its hair pass. Player DNA
        // already provided a strand pipeline before the separate switch.
        let hero = if dna || hero & (NPC_HD_HEAD | NPC_LIVE_POSE | NPC_HAIR_HQ) == (NPC_HD_HEAD | NPC_LIVE_POSE | NPC_HAIR_HQ) {
            hero
        } else {
            hero & !NPC_STRAND_HAIR
        };
        let hero = if hero & NPC_HD_HEAD != 0 && hero & NPC_LIVE_POSE != 0 { hero } else { hero & !NPC_INSET_SHADOWS };
        let hero = if hero & NPC_LIVE_POSE != 0 { hero } else { hero & !NPC_PEOPLE_WARDROBE };
        let portrait = NPC_HD_HEAD | NPC_LIVE_POSE | NPC_HAIR_HQ;
        let hero = if hero & portrait == portrait { hero } else { hero & !NPC_PEOPLE_PORTRAIT };
        let optical = NPC_HD_HEAD | NPC_LIVE_POSE | NPC_EYES;
        let hero = if hero & optical == optical { hero } else { hero & !NPC_EYE_CHART };
        let ordered = NPC_STRAND_HAIR | NPC_HAIR_HQ | NPC_LIVE_POSE | NPC_HD_HEAD;
        let hero = if hero & ordered == ordered { hero } else { hero & !NPC_STRAND_DEPTH_ORDER };
        let hero = hero | if hero != 0 && self.portrait_dof.unwrap_or(false) { NPC_PORTRAIT_DOF } else { 0 };
        // (`--no-npc-dogs` and opt-in living-NPC switches are outside the mask: preserve cleanly)
        let no_dogs = a.npc.no_dogs;
        let daily = a.npc.daily;
        a.npc = NpcLifeOptions::from_mask((a.npc.mask() & !NPC_HERO_ALL) | hero);
        a.npc.daily = daily;
        a.npc.no_dogs = no_dogs;
        a.npc.behavior = self.npc_behavior.unwrap_or(self.npc_llm_mind);
        a.npc.llm_mind = self.npc_llm_mind && a.npc.behavior;
        a.npc.live_motion = self.npc_live_motion.unwrap_or(false);
        a.npc.voice = self.npc_voice.unwrap_or(false);
        a.npc.realism = self.npc_realism.unwrap_or(false);
        a.npc.stories = self.npc_stories.unwrap_or(false);
        a.npc.raw_dialogue = self.npc_raw_dialogue.unwrap_or(false);
        a.npc.carry_grip = self.carry_grip && a.npc.live_pose;
        a.metahuman_actor = self.metahuman_actor.clone();
        a.metahuman_fit = self.metahuman_fit.clone();
        a.metahuman_crowd = self.metahuman_crowd.clone();
        a.npc.human_generator = self.human_generator;
        if self.human_generator.is_some() {
            a.npc.human_body = self.human_body.with_sculpt(self.human_sculpt).with_closeup(self.human_closeup);
            a.npc.human_skeleton = self.human_skeleton;
            a.npc.human_motions = self.human_motions && !self.human_skeleton;
            a.npc.human_recipes = self.human_recipes;
            a.npc.human_proportions = self.human_proportions
                && a.npc.human_body != eo_agents::humans::BodyStyle::Original;
            a.npc.resident_variants = self.resident_variants && a.npc.human_recipes
                && a.npc.human_proportions && a.npc.people_portrait && a.metahuman_crowd.is_some();
        }
        a.npc.no_human_cache = self.no_human_cache;
        a.npc.portrait_hair = self.portrait_hair;
        a.npc.portrait_hair_all = self.portrait_hair_all;
        a.npc.portrait_sculpt = self.portrait_sculpt;
        a.npc.portrait_tint = self.portrait_tint;
        a.player_dna = self.player_dna.as_ref().filter(|(on, _)| *on).and_then(|(_, spec)| spec.clone());
        // (eo-ui light_switches) the critic-gated lighting switches: the table's for this tier (the
        // play look's is High's), the line's `--X` / `--no-X` over them. What an earlier pass took
        // from the line stays (ui.rs re-applies a stored tier with a fresh `Switches`).
        a.light.defaults = eo_ui::light_switches::tier_set(q.name());
        if self.ground_transport && l.ground_bounce_on() {
            let sky = eo_ui::light_switches::LightSet::NONE.with(eo_ui::light_switches::SKY_TRANSPORT, true);
            a.light = a.light.over(sky, sky);
        }
        a.light = a.light.over(self.light_given, self.light_on);
        settle_light(a);
    }
}

/// (eo-ui light_switches) The two lighting switches `LookOptions` carries (`--shop-luminance`,
/// `--lit-windows`), as the choice resolves them: written by `Switches::apply` and again over
/// the stored Settings (ui.rs `apply_feature_overrides`). The rest are read where the shader
/// features are chosen (models.rs). The shop rooms' rule compiles in only beside the hybrid
/// rooms (eo-render `ShaderFeatures::of`), which the play look turns on after the tier.
pub fn settle_light(a: &mut Args) {
    use eo_ui::light_switches::{LIT_WINDOWS, SHOP_LUMINANCE};
    let on = a.light.effective();
    a.look.shop_luminance = on.has(SHOP_LUMINANCE);
    a.look.lit_windows = on.has(LIT_WINDOWS);
}

/// The bench JSON's top-level `lighting` object: the tier and every `LightingOptions` field.
pub fn lighting_json(args: &Args) -> serde_json::Value {
    let l = args.look.lighting;
    let mut v = serde_json::json!({
        "on": l.any(),
        "quality": args.quality.name(),
        "cascade_blend": l.cascade_blend,
        "far_shadows": l.far_shadows,
        "ambient_volume": l.ambient_volume,
        "probe_grid": l.probe_grid,
        "light_shadows": l.light_shadows,
        "light_shadows_lamps": l.shadowed_lamps(),
        "light_shadow_moving": l.light_shadow_moving,
        "headlight_shadows": l.headlight_shadows,
        "lit_fog": l.lit_fog,
        "smooth_time": l.smooth_time,
        "ground_bounce": l.ground_bounce_on(),
        "rt_gi": l.rt_gi,
        "rt_reflect": l.rt_reflect,
        "rt_refine": args.look.rt_refine,
        "glass_rt": args.look.glass_rt,
        "rt_shadows": args.look.rt_shadows,
        "rt_local_lights": args.look.rt_local_lights,
        "neon_lights": args.look.sky.neon_lights,
        "wet_override": args.look.sky.wet_override,
        "wet_surfaces": args.look.sky.wet_surfaces,
        "wet_relief": args.look.sky.wet_relief,
        "screen_reflect": args.look.sky.screen_reflect,
        "lamp_streaks": args.look.sky.lamp_streaks,
        "rear_lamps": args.look.sky.rear_lamps,
        "signal_spill": args.look.sky.signal_spill,
        "vehicle_signal_lights": args.look.sky.vehicle_signal_lights,
        "night_photometry": args.look.sky.night_photometry,
        "lit_rooms": args.look.sky.lit_rooms,
        "room_depth": args.look.sky.room_depth,
        "office_floors": args.look.sky.office_floors,
        "lamp_bounce": args.look.sky.lamp_bounce,
        "lamp_units": args.look.sky.lamp_units,
        "luminaires": args.look.sky.luminaires,
        "god_rays": args.look.sky.god_rays,
        "marine_fog": args.look.sky.marine_fog,
        "hybrid_rooms": args.look.hybrid_rooms,
        "interior_pbr": args.look.interior_pbr,
        "supermarket": args.supermarket,
        "audio_cues": args.audio_cues,
    });
    if let Some(m) = v.as_object_mut() {
        m.insert("path_trace".into(), l.path_trace.into());
        m.insert("pt_restir_di".into(), l.pt_restir_di.into());
        m.insert("sharc".into(), l.sharc.into());
        m.insert("restir_gi".into(), l.restir_gi.into());
        m.insert("pt_specular".into(), l.pt_specular.into());
        m.insert("pt_reference".into(), l.pt_reference.into());
        m.insert("interior_volumes".into(), args.look.interior_volumes.into());
        m.insert("station_patina".into(), args.look.station_patina.into());
        m.insert("station_gi".into(), args.look.station_gi.into());
        m.insert("global_gi".into(), args.look.global_gi.into());
        m.insert("hybrid_reflect".into(), args.look.hybrid_reflect.into());
        m.insert("radiance_cache".into(), args.look.radiance_cache.into());
        m.insert("restir_di".into(), args.look.restir_di.into());
        m.insert("underwater_gi_atten".into(), args.look.underwater_gi_atten.into());
        m.insert("global_patina".into(), args.look.global_patina.into());
        m.insert("ms_ggx".into(), args.look.ms_ggx.into());
        m.insert("pbr_features".into(), args.look.pbr.0.into());
        m.insert("ground_contact_blend".into(), args.look.ground_contact_blend.into());
        m.insert("micro_shadow".into(), args.look.micro_shadow.into());
        m.insert("kit_scan_gaps".into(), args.look.kit_scan_gaps.into());
        m.insert("taa".into(), args.look.sky.taa.into());
        m.insert("tsr".into(), args.look.sky.tsr.into());
        m.insert("cmaa2".into(), args.look.sky.cmaa2.into());
        m.insert("metalfx".into(), args.look.sky.metalfx.into());
        m.insert("aniso_16x".into(), args.look.aniso_16x.into());
        m.insert("procedural_aa".into(), args.look.procedural_aa.into());
        m.insert("z_stabilize".into(), args.look.z_stabilize.into());
        m.insert("taa_polish".into(), args.look.sky.taa_polish.into());
        m.insert("render_scale".into(), args.look.sky.render_scale.into());
        m.insert("drs_target_fps".into(), args.look.sky.drs_target_fps.into());
        m.insert("drs_min_scale".into(), args.look.sky.drs_min_scale.into());
        m.insert("rcas".into(), args.look.sky.rcas.into());
        m.insert("auto_exposure_v2".into(), args.look.sky.auto_exposure_v2.into());
        m.insert("dof".into(), args.look.sky.dof.into());
        m.insert("motion_blur".into(), args.look.sky.motion_blur.into());
        m.insert("bloom".into(), args.look.sky.bloom.into());
        m.insert("bloom_karis".into(), args.look.sky.bloom_karis.into());
        m.insert("motion_vectors".into(), args.look.sky.motion_vectors.into());
        m.insert("photoreal".into(), args.look.photoreal.into());
        m.insert("npc_behavior".into(), args.npc.behavior.into());
        m.insert("npc_llm_mind".into(), args.npc.llm_mind.into());
        m.insert("npc_live_motion".into(), args.npc.live_motion.into());
        m.insert("npc_voice".into(), args.npc.voice.into());
        m.insert("npc_realism".into(), args.npc.realism.into());
        m.insert("npc_stories".into(), args.npc.stories.into());
        m.insert("npc_raw_dialogue".into(), args.npc.raw_dialogue.into());
    }
    v
}

/// Last explicit occurrence of `on` or `off` in `raw` (`None` if neither appeared).
fn switch_last(raw: &[String], on: &str, off: &str) -> Option<bool> {
    raw.iter().rev().find(|s| *s == on || *s == off).map(|s| s == on)
}

/// Request secondary visibility, with screen lighting available on adapters without ray queries.
pub fn apply_dynamic_lighting(raw: &[String], a: &mut Args) {
    if crate::last_switch_in(raw, "dynamic-lighting") != Some(true) {
        return;
    }
    // Respect individual path overrides. Screen lighting also runs without
    // native ray queries and fills gaps during cache warm-up.
    let allowed = |name| crate::last_switch_in(raw, name) != Some(false);
    a.look.dynamic_lighting = true;
    a.look.screen_gi = allowed("screen-gi");
    a.look.sky.ssr = allowed("ssr");
    a.look.hybrid_reflect = allowed("hybrid-reflect") && a.look.sky.ssr;
    a.look.lighting.rt_reflect = allowed("rt-reflect");
    a.look.radiance_cache = allowed("radiance-cache");
    a.look.underwater_gi_atten = a.look.radiance_cache && allowed("underwater-gi-atten");
    a.look.rt_refine = allowed("rt-refine");
    a.look.rt_local_lights = allowed("rt-local-lights");
}

/// (`--light-field`, off everywhere) One runtime path for the indirect light, with nothing baked
/// per place: the world cache (`--radiance-cache` with `--dynamic-lighting`'s hit light) fed by
/// hardware rays, the traced gather (`--rt-gi`) that reads it, the composite's full replacement
/// on the city's surfaces and the occlusion target's feed for everything drawn after it. It turns
/// the ambient volume off (and with it the ground bounce and the occluder light, which stand on
/// it): the rays, not the bake, see the sky. Each piece keeps its own `--no-X`, and an explicit
/// `--ambient-volume N` keeps the volume for a diagnosis. Without ray queries eo-render says so
/// and the frame is the play look's as before (models.rs).
pub fn apply_light_field(raw: &[String], a: &mut Args) {
    if crate::last_switch_in(raw, "light-field") != Some(true) {
        return;
    }
    let allowed = |name| crate::last_switch_in(raw, name) != Some(false);
    a.look.light_field = true;
    a.look.lighting.rt_gi = allowed("rt-gi");
    a.look.radiance_cache = allowed("radiance-cache");
    a.look.dynamic_lighting = allowed("dynamic-lighting");
    a.look.rt_local_lights = allowed("rt-local-lights");
    a.look.rt_refine = allowed("rt-refine");
    if !raw.iter().any(|s| s == "--ambient-volume") {
        a.look.lighting.ambient_volume = 0;
        a.look.lighting.ground_bounce = false;
        a.look.occluder_light = false;
    }
}

/// (`--photoreal`) Expand the photorealism bundle over `a` (after `Switches::apply` and
/// `play_look_defaults`), leaving every individual `--no-*` kill switch authoritative and
/// touching nothing when `a.look.photoreal` is false (`medium`, plain `--bench`, and default
/// `--play` / `--play-look` remain bit-for-bit untouched).
pub fn apply_photoreal_bundle(raw: &[String], a: &mut Args) {
    if !a.look.photoreal {
        return;
    }
    if switch_last(raw, "--air-lens", "--no-air-lens") != Some(false) {
        a.look.air_lens = true;
    }
    if switch_last(raw, "--cinematic-shaders", "--no-cinematic-shaders") != Some(false) {
        a.look.cinematic_shaders = true;
    }
    if switch_last(raw, "--grade-retune", "--no-grade-retune") != Some(false) {
        a.look.grade_retune = true;
    }
    if a.look.sky.cine_camera && switch_last(raw, "--camera-chroma", "--no-camera-chroma") != Some(false) {
        a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_CHROMA;
    }
}

/// (`--photoreal`) Resolved `--light-balance` state: explicit `--light-balance`/`--no-light-balance`
/// wins, otherwise enabled when `--photoreal` is active.
pub fn photoreal_light_balance(raw: &[String], photoreal: bool) -> bool {
    match switch_last(raw, eo_render::light_balance::SWITCH_ON, eo_render::light_balance::SWITCH_OFF) {
        Some(v) => v,
        None => photoreal,
    }
}

/// (`--photoreal`) Resolved `--shade-fix` state: explicit `--shade-fix`/`--no-shade-fix`
/// wins, otherwise enabled when `--photoreal` is active.
pub fn photoreal_shade_fix(raw: &[String], photoreal: bool) -> bool {
    match eo_render::shade_fix::last_given(raw) {
        Some(v) => v,
        None => photoreal,
    }
}

/// The bench JSON's `rt` object (`--rt-gi`, `--rt-reflect`): for each pass
/// whether it was asked for and runs (a device with ray queries), its
/// settings and what it did; the traced scene and the G-buffer.
pub fn rt_json(args: &Args, renderer: &eo_render::Renderer) -> serde_json::Value {
    serde_json::json!({
        "gi": {
            "asked": args.look.lighting.rt_gi,
            "live": renderer.rt_gi().is_some(),
            "config": renderer.rt_gi().map(|r| r.config.json()),
            "stats": renderer.rt_gi().map(|r| r.stats().json()),
            "target_bytes": renderer.rt_gi().map(|r| r.target_bytes()),
        },
        "reflect": {
            "asked": args.look.lighting.rt_reflect,
            "glass_rt": args.look.glass_rt,
            "live": renderer.rt_reflect().is_some(),
            "config": renderer.rt_reflect().map(|r| r.config.json()),
            "stats": renderer.rt_reflect().map(|r| r.stats().json()),
            "target_bytes": renderer.rt_reflect().map(|r| r.target_bytes()),
        },
        "shadows": {
            "asked": args.look.rt_shadows,
            "live": renderer.rt_shadow().is_some(),
            "config": renderer.rt_shadow().map(|r| r.config.json()),
            "stats": renderer.rt_shadow().map(|r| r.stats().json()),
            "target_bytes": renderer.rt_shadow().map(|r| r.target_bytes()),
        },
        "path_trace": {
            "asked": args.look.lighting.path_trace,
            "live": renderer.rt_path_trace().is_some(),
            "config": renderer.rt_path_trace().map(|r| r.config.json()),
            "stats": renderer.rt_path_trace().map(|r| r.stats().json()),
            "target_bytes": renderer.rt_path_trace().map(|r| r.target_bytes()),
        },
        "sharc": {
            "asked": args.look.lighting.sharc,
            "live": renderer.rt_sharc().is_some(),
            "config": renderer.rt_sharc().map(|r| r.config.json()),
            "stats": renderer.rt_sharc().map(|r| r.stats().json()),
            "target_bytes": renderer.rt_sharc().map(|r| r.target_bytes()),
        },
        "pt_restir_di": {
            "asked": args.look.lighting.pt_restir_di,
            "live": renderer.rt_restir_di().is_some(),
            "config": renderer.rt_restir_di().map(|r| r.config.json()),
            "stats": renderer.rt_restir_di().map(|r| r.stats().json()),
            "target_bytes": renderer.rt_restir_di().map(|r| r.target_bytes()),
        },
        "gbuffer_bytes": renderer.rt_composite().map(|c| c.bytes()),
        "scene_config": renderer.rt_scene().map(|s| s.config.json()),
        "scene_stats": renderer.rt_scene().map(|s| s.stats().json()),
    })
}

/// The bench JSON's top-level `grime` object (surface weathering, `--grime`).
pub fn grime_json(args: &Args) -> serde_json::Value {
    serde_json::json!({
        "on": args.look.grime > 0,
        "level": args.look.grime,
        "weathering_decals": eo_render::cc0_decals::weathering(),
    })
}

/// The bench JSON's top-level `street_life` object (`--street-life`): the level and
/// the survey the placement read (eo-render street_life.rs).
pub fn street_life_json(args: &Args) -> serde_json::Value {
    let s = eo_render::street_life::stats();
    serde_json::json!({
        "on": args.look.street_life > 0,
        "level": args.look.street_life,
        "placing": eo_render::street_life::level(),
        "buildings_classed": s.buildings_classed,
        "trees": s.trees,
        "structures": s.structures,
    })
}

/// The bench JSON's top-level `car_detail` object (`--car-detail`): the level and
/// the vehicle tiers it sets (eo-render `Tiers::with_car_detail`), whether the
/// agents are drawn or not.
pub fn car_detail_json(args: &Args) -> serde_json::Value {
    let tiers = eo_agents::catalog::AgentsJs::load().ok().map(|js| eo_render::agents::Tiers::from_js(&js).with_car_detail(args.car_detail));
    serde_json::json!({
        "on": args.car_detail > 0,
        "level": args.car_detail,
        "far_body": args.car_detail > 0,
        "vehicle_radius_m": tiers.map(|t| t.veh_radius),
        "vehicle_cap_lod0_lod1": tiers.map(|t| [t.veh_cap[0], t.veh_cap[1]]),
    })
}

/// The bench JSON's top-level `surveyed_furniture` object (`--surveyed-furniture`).
pub fn surveyed_furniture_json(args: &Args) -> serde_json::Value {
    serde_json::json!({ "on": args.props2.surveyed_furniture, "rare_kinds": eo_props::furniture::RARE_KINDS, "commerce_kinds": eo_props::furniture::COMMERCE_KINDS })
}

/// The bench JSON's top-level `tree_basins` object (`--tree-basins`).
pub fn tree_basins_json(args: &Args) -> serde_json::Value {
    serde_json::json!({ "on": args.props2.tree_basins })
}

/// The bench JSON's top-level `stand_ins` object (`--stand-ins`).
pub fn stand_ins_json(args: &Args) -> serde_json::Value {
    serde_json::json!({ "on": args.props2.stand_ins })
}

/// The bench JSON's top-level `facade_clutter` object (`--facade-clutter`): the level,
/// the one the planner draws and its kit tile cache tag (eo-kit clutter.rs).
pub fn facade_clutter_json(args: &Args) -> serde_json::Value {
    serde_json::json!({
        "on": args.facade_clutter > 0,
        "level": args.facade_clutter,
        "planning": eo_kit::clutter::level(),
        "cache_tag": eo_kit::clutter::cache_tag(),
    })
}

/// The bench JSON's top-level `shop_light` object (`--shop-light`): the level,
/// the reach the lights are gathered within and the placement's census
/// (`shop_census`, once eo-app's placement has run; null before or without it).
pub fn shop_light_json(args: &Args, census: Option<&eo_render::shop_lights::ShopStats>) -> serde_json::Value {
    serde_json::json!({
        "on": args.look.sky.shop_light > 0 || args.look.sky.neon_lights,
        "level": args.look.sky.shop_light,
        "neon_lights": args.look.sky.neon_lights,
        "reach_m": eo_render::shop_lights::reach_m(args.look.sky.shop_light),
        "census": census.map(|c| serde_json::json!({
            "planned": c.planned, "buildings": c.with_bays, "bays": c.bays, "shops": c.shops, "lights": c.lights,
            "neon_lights": c.neon_lights,
            "by_kind": c.by_kind.iter().map(|(k, n)| (k.to_string(), serde_json::json!(n))).collect::<serde_json::Map<_, _>>(),
            "vacant": c.vacant, "boarded": c.boarded, "work_lit": c.work_lit, // (stage N2) the one vacancy rule
            "ms": c.ms,
        })),
    })
}

/// The bench JSON's top-level `look_profile` object (`--look`): the profile and
/// the cinematic look's departures from the default's physical references.
pub fn look_profile_json(args: &Args) -> serde_json::Value {
    serde_json::json!({
        "on": args.look.look.is_cinematic(),
        "profile": args.look.look.name(),
        "deviations": eo_render::look::CINEMATIC_DEVIATIONS.iter().map(|d| serde_json::json!({ "name": d.name, "cinematic": d.cinematic, "default": d.default, "reason": d.reason })).collect::<Vec<_>>(),
    })
}

/// The bench JSON's top-level `photo_finish` object (`--photo-finish`): the level and
/// the clear air's visual range it draws (eo-sky `photo`).
pub fn photo_finish_json(args: &Args) -> serde_json::Value {
    serde_json::json!({
        "on": args.look.photo_finish > 0,
        "level": args.look.photo_finish,
        "clear_visual_range_km": eo_sky::photo::visual_range_km(eo_sky::weather::CLEAR.haze),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &[&str]) -> Args {
        let raw: Vec<String> = line.iter().map(|s| s.to_string()).collect();
        crate::parse_args_from(&raw).unwrap_or_else(|e| panic!("{line:?}: {e:#}"))
    }

    /// `Args` has no PartialEq; its Debug form names every field and value.
    fn same(a: &Args, b: &Args) -> bool {
        format!("{a:?}") == format!("{b:?}")
    }

    #[test]
    fn rt_refine_is_off_on_every_tier_and_on_in_the_play_look() {
        for line in [&[][..], &["--quality", "low"], &["--quality", "high"], &["--quality", "hyper"], &["--rt-gi"]] {
            assert!(!parse(line).look.rt_refine, "{line:?}");
        }
        // (the blind review of 2026-12-05) on in the play look, `--no-rt-refine` turns it off
        assert!(parse(&["--play-look"]).look.rt_refine);
        assert!(!parse(&["--play-look", "--no-rt-refine"]).look.rt_refine);
        assert!(parse(&["--rt-gi", "--rt-refine", "--quality", "hyper"]).look.rt_refine, "a tier does not undo it");
        assert!(!parse(&["--rt-refine", "--no-rt-refine"]).look.rt_refine);
        assert!(crate::net::parse_connect_for_test(&["--connect", "local", "--rt-refine"].map(String::from)).is_ok());
    }

    #[test]
    fn glass_rt_is_off_on_every_tier_and_expands_cleanly() {
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"]] {
            let a = parse(line);
            assert!(!a.look.glass_rt, "{line:?}");
        }
        for line in [&["--play-look"][..], &["--play-look", "--quality", "hyper"]] {
            let a = parse(line);
            assert!(a.look.glass_rt && a.look.lighting.rt_reflect && a.look.unified_reflect && a.look.window_sunlight, "{line:?}");
            assert!(a.look.rt_refine && a.look.lighting.rt_gi, "{line:?}: the play look turns --rt-refine and --realtime-gi (--rt-gi) on");
            assert!(!parse(&["--play-look", "--no-realtime-gi"]).look.lighting.rt_gi);
        }
        assert!(!parse(&["--play-look", "--no-glass-rt"]).look.glass_rt);
        let on = parse(&["--glass-rt", "--quality", "hyper"]);
        assert!(on.look.glass_rt && on.look.lighting.rt_reflect && on.look.rt_refine && on.look.unified_reflect && on.look.window_sunlight);
        assert!(!on.look.lighting.rt_gi, "--glass-rt must not force --rt-gi");
        let off = parse(&["--glass-rt", "--no-glass-rt"]);
        assert!(!off.look.glass_rt && !off.look.lighting.rt_reflect && !off.look.rt_refine && !off.look.unified_reflect && !off.look.window_sunlight);
        assert_eq!(lighting_json(&on)["glass_rt"], true);
        assert_eq!(lighting_json(&off)["glass_rt"], false);
        assert!(crate::net::parse_connect_for_test(&["--connect", "local", "--glass-rt"].map(String::from)).is_ok());
    }

    #[test]
    fn rt_shadows_is_off_on_every_tier_and_toggles_cleanly() {
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"]] {
            let a = parse(line);
            assert!(!a.look.rt_shadows, "{line:?}");
        }
        // (out of the play look since 2026-12-03: opt-in there too)
        for line in [&["--play-look"][..], &["--play-look", "--quality", "hyper"]] {
            assert!(!parse(line).look.rt_shadows, "{line:?}");
        }
        assert!(parse(&["--play-look", "--rt-shadows"]).look.rt_shadows);
        assert!(!parse(&["--play-look", "--rt-shadows", "--no-rt-shadows"]).look.rt_shadows);
        let on = parse(&["--rt-shadows", "--quality", "hyper"]);
        assert!(on.look.rt_shadows);
        assert!(!on.look.glass_rt && !on.look.lighting.rt_reflect && !on.look.lighting.rt_gi, "--rt-shadows must not force other RT passes");
        let combo = parse(&["--glass-rt", "--rt-shadows"]);
        assert!(combo.look.rt_shadows && combo.look.glass_rt && combo.look.lighting.rt_reflect);
        let off = parse(&["--rt-shadows", "--no-rt-shadows"]);
        assert!(!off.look.rt_shadows);
        assert_eq!(lighting_json(&on)["rt_shadows"], true);
        assert_eq!(lighting_json(&off)["rt_shadows"], false);
        assert!(crate::net::parse_connect_for_test(&["--connect", "local", "--rt-shadows"].map(String::from)).is_ok());
    }

    #[test]
    fn pillar_4b_cli_switches_and_high_hyper_night_wet_alignment() {
        // Medium default remains 100% unchanged for all Pillar 4B night/wet features.
        let med = parse(&[]);
        assert!(!med.look.sky.neon_lights && !med.look.sky.wet_surfaces && !med.look.sky.wet_relief);
        assert!(!med.look.sky.screen_reflect && !med.look.sky.lamp_streaks && !med.look.street_pbr);
        assert!(!med.look.sky.rear_lamps && !med.look.sky.signal_spill && !med.look.sky.vehicle_signal_lights);
        assert!(!med.look.sky.night_photometry && !med.look.sky.lit_rooms && !med.look.sky.room_depth);
        assert!(!med.look.sky.office_floors && !med.look.sky.lamp_bounce && !med.look.sky.lamp_units);
        assert!(!med.look.sky.luminaires && !med.props2.luminaires && !med.look.car_signals);
        assert_eq!(med.look.sky.wet_override, None);
        assert!(med.look.rt_local_lights, "rt_local_lights defaults true when RT is active");

        // High, Hyper, and --play-look enable the aligned night + wet stack without fragment car_signals bloat.
        for line in [&["--quality", "high"][..], &["--quality", "hyper"], &["--play-look"]] {
            let a = parse(line);
            assert!(a.look.sky.neon_lights, "{line:?}");
            assert!(a.look.sky.wet_surfaces && a.look.sky.wet_relief && a.look.sky.screen_reflect && a.look.sky.lamp_streaks, "{line:?}");
            assert!(a.look.street_pbr, "{line:?}");
            assert!(a.look.sky.rear_lamps && a.look.sky.signal_spill && a.look.sky.vehicle_signal_lights, "{line:?}");
            assert!(a.look.sky.night_photometry && a.look.sky.lit_rooms && a.look.sky.room_depth && a.look.sky.office_floors, "{line:?}");
            assert!(a.look.sky.lamp_bounce && a.look.sky.lamp_units && a.look.sky.luminaires && a.props2.luminaires, "{line:?}");
            assert!(!a.look.car_signals, "{line:?}: compute signals stay decoupled from fragment agents_draw");
            assert_eq!(a.look.sky.wet_override, None, "{line:?}: --wet override stays opt-in");
        }

        // Individual --no-* kill switches override high/hyper wherever they stand on the command line.
        let kill_before = parse(&[
            "--no-neon-lights", "--no-wet-relief", "--no-screen-reflect", "--no-lamp-streaks",
            "--no-street-pbr", "--no-rear-lamps", "--no-signal-spill", "--no-vehicle-signal-lights",
            "--no-lit-rooms", "--no-room-depth", "--no-office-floors", "--no-lamp-bounce",
            "--no-lamp-units", "--no-luminaires", "--quality", "high",
        ]);
        assert!(!kill_before.look.sky.neon_lights && !kill_before.look.sky.wet_relief && !kill_before.look.sky.screen_reflect);
        assert!(!kill_before.look.sky.lamp_streaks && !kill_before.look.street_pbr && !kill_before.look.sky.rear_lamps);
        assert!(!kill_before.look.sky.signal_spill && !kill_before.look.sky.vehicle_signal_lights);
        assert!(!kill_before.look.sky.lit_rooms && !kill_before.look.sky.room_depth && !kill_before.look.sky.office_floors);
        assert!(!kill_before.look.sky.lamp_bounce && !kill_before.look.sky.lamp_units && !kill_before.look.sky.luminaires && !kill_before.props2.luminaires);
        assert!(kill_before.look.sky.wet_surfaces && kill_before.look.sky.night_photometry, "untouched flags stay on");
        let no_wet_grp = parse(&["--quality", "hyper", "--no-wet-surfaces", "--no-night-photometry", "--no-car-signals"]);
        assert!(!no_wet_grp.look.sky.wet_surfaces && !no_wet_grp.look.sky.wet_relief && !no_wet_grp.look.sky.screen_reflect && !no_wet_grp.look.sky.lamp_streaks);
        assert!(!no_wet_grp.look.sky.night_photometry && !no_wet_grp.look.sky.rear_lamps && !no_wet_grp.look.sky.vehicle_signal_lights);

        // --neon-lights on medium moves only neon_lights.
        let mut neon_med = parse(&["--bench", "--neon-lights"]);
        assert!(neon_med.look.sky.neon_lights);
        neon_med.look.sky.neon_lights = false;
        assert!(same(&neon_med, &parse(&["--bench"])));

        // --wet <0..1> / bare --wet / --no-wet override without forcing rain.
        let wet_val = parse(&["--wet", "0.65"]);
        assert_eq!(wet_val.look.sky.wet_override, Some(0.65));
        assert!(wet_val.look.sky.wet);
        let wet_bare = parse(&["--wet", "--bench"]);
        assert_eq!(wet_bare.look.sky.wet_override, Some(0.75));
        assert!(wet_bare.bench);
        let no_wet = parse(&["--wet", "0.8", "--no-wet"]);
        assert_eq!(no_wet.look.sky.wet_override, Some(0.0));
        assert!(!no_wet.look.sky.wet);
        let re_wet = parse(&["--no-wet", "--wet", "0.4"]);
        assert_eq!(re_wet.look.sky.wet_override, Some(0.4));
        assert!(re_wet.look.sky.wet);
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--wet", "1.5"]).is_err(), "wet > 1.0 refused");
        assert!(raw(&["--wet", "-0.1"]).is_err(), "wet < 0.0 refused");
        assert!(raw(&["--wet", "damp"]).is_err(), "non-numeric wet refused");

        // --rt-local-lights / --no-rt-local-lights toggle cleanly.
        let rt_off = parse(&["--glass-rt", "--no-rt-local-lights"]);
        assert!(!rt_off.look.rt_local_lights);
        assert_eq!(lighting_json(&rt_off)["rt_local_lights"], false);
        let rt_on = parse(&["--no-rt-local-lights", "--rt-local-lights"]);
        assert!(rt_on.look.rt_local_lights);
        assert_eq!(lighting_json(&rt_on)["rt_local_lights"], true);

        // Online --connect accepts all new switches.
        assert!(crate::net::parse_connect_for_test(&["--connect", "local", "--neon-lights", "--wet", "0.6", "--no-rt-local-lights"].map(String::from)).is_ok());
    }

    #[test]
    fn hybrid_rooms_is_off_on_every_tier_and_toggles_cleanly() {
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"]] {
            let a = parse(line);
            assert!(!a.look.hybrid_rooms, "{line:?}");
        }
        for line in [&["--play-look"][..], &["--play-look", "--quality", "hyper"]] {
            assert!(parse(line).look.hybrid_rooms, "{line:?}");
        }
        assert!(!parse(&["--play-look", "--no-hybrid-rooms"]).look.hybrid_rooms);
        let on = parse(&["--hybrid-rooms", "--quality", "hyper"]);
        assert!(on.look.hybrid_rooms && on.look.window_sunlight);
        assert!(!on.look.glass_rt && !on.look.lighting.rt_reflect && !on.look.lighting.rt_gi, "--hybrid-rooms must not force RT passes");
        let combo = parse(&["--glass-rt", "--hybrid-rooms"]);
        assert!(combo.look.hybrid_rooms && combo.look.glass_rt && combo.look.lighting.rt_reflect);
        let off = parse(&["--hybrid-rooms", "--no-hybrid-rooms"]);
        assert!(!off.look.hybrid_rooms && !off.look.window_sunlight);
        assert_eq!(lighting_json(&on)["hybrid_rooms"], true);
        assert_eq!(lighting_json(&off)["hybrid_rooms"], false);
        assert!(crate::net::parse_connect_for_test(&["--connect", "local", "--hybrid-rooms"].map(String::from)).is_ok());
    }

    #[test]
    fn the_market_and_rt_refine_are_off_on_every_tier_and_on_in_the_play_look() {
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"]] {
            let a = parse(line);
            assert!(!a.supermarket && !a.look.interior_pbr && !a.look.rt_refine, "{line:?}");
        }
        // (the blind review of 2026-12-05) the market and `--rt-refine` in the play look; the
        // market's interior shading stays opt-in
        for line in [&["--play-look"][..], &["--play-look", "--quality", "hyper"]] {
            let a = parse(line);
            assert!(a.supermarket && !a.look.interior_pbr && a.look.rt_refine, "{line:?}");
        }
        let a = parse(&["--supermarket", "--interior-pbr", "--rt-refine", "--quality", "hyper"]);
        assert!(a.supermarket && a.look.interior_pbr && a.look.rt_refine, "a tier does not undo them");
        let a = parse(&["--interior-pbr", "--no-interior-pbr", "--rt-refine", "--no-rt-refine", "--supermarket", "--no-supermarket"]);
        assert!(!a.supermarket && !a.look.interior_pbr && !a.look.rt_refine);
    }

    #[test]
    fn interior_volumes_auto_enables_for_interiors_and_keeps_outdoor_medium_clean() {
        // The play look draws the stations, and their light with them (owner, 2026-12-08: real
        // places are part of the map; main.rs tests the play look's station light). Without the
        // stations it keeps all three off, as the outdoor tiers do.
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"]] {
            let a = parse(line);
            assert!(!a.look.interior_volumes, "default outdoor tier must keep interior_volumes off: {line:?}");
        }
        let no_stations = parse(&["--play-look", "--no-subway"]);
        assert!(
            !no_stations.look.interior_volumes && !no_stations.look.station_patina && !no_stations.look.station_gi,
            "the play look without the stations keeps their light off"
        );
        // Auto-enabled with `--subway`, `--supermarket`, or `--interior-pbr`
        assert!(parse(&["--subway"]).look.interior_volumes);
        assert!(parse(&["--subway", "--subway-art"]).look.interior_volumes);
        assert!(parse(&["--supermarket"]).look.interior_volumes);
        assert!(parse(&["--interior-pbr"]).look.interior_volumes);
        // Kill-switch `--no-interior-volumes` overrides auto-enable cleanly (either order)
        assert!(!parse(&["--subway", "--subway-art", "--no-interior-volumes"]).look.interior_volumes);
        assert!(!parse(&["--no-interior-volumes", "--subway"]).look.interior_volumes);
        assert!(!parse(&["--supermarket", "--interior-pbr", "--no-interior-volumes"]).look.interior_volumes);
        // Explicit opt-in `--interior-volumes` works standalone (for GGB/Bay Bridge/Ferry/Conservatory/Dolores)
        let on = parse(&["--interior-volumes"]);
        assert!(on.look.interior_volumes);
        assert_eq!(lighting_json(&on)["interior_volumes"], true);
        // `--station-patina` auto-enables only with `--subway`, stays off in outdoor tiers, and obeys `--no-station-patina`.
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"]] {
            assert!(!parse(line).look.station_patina, "outdoor tier must keep station_patina off: {line:?}");
        }
        assert!(parse(&["--subway"]).look.station_patina);
        assert!(parse(&["--subway", "--subway-art"]).look.station_patina);
        assert!(!parse(&["--subway", "--subway-art", "--no-station-patina"]).look.station_patina);
        assert!(parse(&["--station-patina"]).look.station_patina);
        assert_eq!(lighting_json(&parse(&["--station-patina"]))["station_patina"], true);
        assert!(parse(&["--subway"]).look.station_gi);
        assert!(!parse(&["--subway", "--no-station-gi"]).look.station_gi);
        assert!(!parse(&[]).look.station_gi);
        assert_eq!(lighting_json(&parse(&["--subway", "--no-station-gi"]))["station_gi"], false);
        let off = parse(&["--interior-volumes", "--no-interior-volumes"]);
        assert!(!off.look.interior_volumes);
        assert_eq!(lighting_json(&off)["interior_volumes"], false);
        assert!(crate::net::parse_connect_for_test(&["--connect", "local", "--interior-volumes"].map(String::from)).is_ok());
    }

    #[test]
    fn global_lighting_switches_default_off_and_toggle_cleanly() {
        for line in [
            &[][..],
            &["--quality", "low"],
            &["--quality", "medium"],
            &["--quality", "high"],
            &["--quality", "hyper"],
            &["--subway"],
            &["--play-look", "--no-realtime-gi"],
            &["--play-look", "--quality", "hyper", "--no-realtime-gi"],
        ] {
            let a = parse(line);
            assert!(
                !a.look.global_gi && !a.look.hybrid_reflect && !a.look.radiance_cache && !a.look.global_patina,
                "all 4 global lighting switches must default off for {line:?}"
            );
            let j = lighting_json(&a);
            assert_eq!(j["global_gi"], false, "{line:?}");
            assert_eq!(j["hybrid_reflect"], false, "{line:?}");
            assert_eq!(j["radiance_cache"], false, "{line:?}");
            assert_eq!(j["global_patina"], false, "{line:?}");
        }
        // `--play-look` enables `--realtime-gi` (DDGI radiance cache + hybrid reflections), while `--global-gi` and `--global-patina` stay opt-in.
        for line in [&["--play-look"][..], &["--play-look", "--quality", "hyper"]] {
            let a = parse(line);
            assert!(!a.look.global_gi && a.look.hybrid_reflect && a.look.radiance_cache && !a.look.global_patina, "{line:?}");
            let j = lighting_json(&a);
            assert_eq!(j["radiance_cache"], true, "{line:?}");
        }
        assert!(!parse(&["--play-look", "--no-radiance-cache"]).look.radiance_cache);

        // Individual opt-in, independence, tier survival, `--play-look` survival, and last-flag-wins kill switches.
        let gi = parse(&["--global-gi", "--quality", "hyper"]);
        assert!(gi.look.global_gi && !gi.look.hybrid_reflect && !gi.look.radiance_cache && !gi.look.global_patina);
        assert_eq!(lighting_json(&gi)["global_gi"], true);
        assert!(!parse(&["--global-gi", "--no-global-gi"]).look.global_gi);
        assert!(parse(&["--no-global-gi", "--global-gi"]).look.global_gi);
        assert!(parse(&["--play-look", "--global-gi"]).look.global_gi);
        assert!(!parse(&["--play-look", "--global-gi", "--no-global-gi"]).look.global_gi);

        let hr = parse(&["--hybrid-reflect", "--quality", "hyper"]);
        assert!(!hr.look.global_gi && hr.look.hybrid_reflect && !hr.look.radiance_cache && !hr.look.global_patina);
        assert_eq!(lighting_json(&hr)["hybrid_reflect"], true);
        assert!(!parse(&["--hybrid-reflect", "--no-hybrid-reflect"]).look.hybrid_reflect);
        assert!(parse(&["--no-hybrid-reflect", "--hybrid-reflect"]).look.hybrid_reflect);
        assert!(parse(&["--play-look", "--hybrid-reflect"]).look.hybrid_reflect);
        assert!(!parse(&["--play-look", "--hybrid-reflect", "--no-hybrid-reflect"]).look.hybrid_reflect);

        let rc = parse(&["--radiance-cache", "--quality", "hyper"]);
        assert!(!rc.look.global_gi && !rc.look.hybrid_reflect && rc.look.radiance_cache && !rc.look.global_patina);
        assert!(!rc.look.lighting.rt_gi && !rc.look.lighting.rt_reflect && !rc.look.glass_rt && !rc.look.rt_shadows, "--radiance-cache must not force other RT switches");
        assert_eq!(lighting_json(&rc)["radiance_cache"], true);
        assert!(parse(&["--no-radiance-cache", "--radiance-cache"]).look.radiance_cache);
        assert!(parse(&["--play-look", "--radiance-cache"]).look.radiance_cache);
        assert!(!parse(&["--play-look", "--radiance-cache", "--no-radiance-cache"]).look.radiance_cache);
        let rc_off = parse(&["--radiance-cache", "--no-radiance-cache"]);
        assert!(!rc_off.look.radiance_cache);
        assert_eq!(lighting_json(&rc_off)["radiance_cache"], false);

        let gp = parse(&["--global-patina", "--quality", "hyper"]);
        assert!(!gp.look.global_gi && !gp.look.hybrid_reflect && !gp.look.radiance_cache && gp.look.global_patina);
        assert_eq!(lighting_json(&gp)["global_patina"], true);
        assert!(!parse(&["--global-patina", "--no-global-patina"]).look.global_patina);
        assert!(parse(&["--no-global-patina", "--global-patina"]).look.global_patina);
        assert!(parse(&["--play-look", "--global-patina"]).look.global_patina);
        assert!(!parse(&["--play-look", "--global-patina", "--no-global-patina"]).look.global_patina);

        // All 4 enabled together, then turned back off cleanly, and accepted by `--connect`.
        let all_on = parse(&["--global-gi", "--hybrid-reflect", "--radiance-cache", "--global-patina"]);
        assert!(all_on.look.global_gi && all_on.look.hybrid_reflect && all_on.look.radiance_cache && all_on.look.global_patina);
        let all_off = parse(&["--global-gi", "--hybrid-reflect", "--radiance-cache", "--global-patina", "--no-global-gi", "--no-hybrid-reflect", "--no-radiance-cache", "--no-global-patina"]);
        assert!(!all_off.look.global_gi && !all_off.look.hybrid_reflect && !all_off.look.radiance_cache && !all_off.look.global_patina);
        assert!(crate::net::parse_connect_for_test(&[
            "--connect", "local",
            "--global-gi", "--no-global-gi",
            "--hybrid-reflect", "--no-hybrid-reflect",
            "--radiance-cache", "--no-radiance-cache",
            "--underwater-gi-atten", "--no-underwater-gi-atten",
            "--unified-gi", "--no-unified-gi",
            "--realtime-gi", "--no-realtime-gi",
            "--rt-dynamic-lights", "--no-rt-dynamic-lights",
            "--rt-screen-trace", "--no-rt-screen-trace",
            "--global-patina", "--no-global-patina",
        ].map(String::from)).is_ok());

        // `--unified-gi` and `--underwater-gi-atten` / `--no-underwater-gi-atten` parity & kill switches:
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"], &["--play-look", "--no-realtime-gi"]] {
            let a = parse(line);
            assert!(!a.look.underwater_gi_atten, "default/tier must keep underwater_gi_atten off: {line:?}");
            assert_eq!(lighting_json(&a)["underwater_gi_atten"], false, "{line:?}");
        }
        // `--radiance-cache` auto-enables underwater GI attenuation unless `--no-underwater-gi-atten`.
        assert!(parse(&["--radiance-cache"]).look.underwater_gi_atten);
        assert!(!parse(&["--radiance-cache", "--no-underwater-gi-atten"]).look.underwater_gi_atten);
        assert!(!parse(&["--no-underwater-gi-atten", "--radiance-cache"]).look.underwater_gi_atten);
        // `--unified-gi` bundles `--radiance-cache`, `--underwater-gi-atten`, `--rt-local-lights`,
        // `--hybrid-reflect`, and `--rail-lighting` (`--train-platform-light`).
        let ugi = parse(&["--unified-gi"]);
        assert!(
            ugi.look.radiance_cache
                && ugi.look.underwater_gi_atten
                && ugi.look.rt_local_lights
                && ugi.look.hybrid_reflect
                && ugi.look.rail_lighting
        );
        assert_eq!(lighting_json(&ugi)["radiance_cache"], true);
        assert_eq!(lighting_json(&ugi)["underwater_gi_atten"], true);
        assert_eq!(lighting_json(&ugi)["hybrid_reflect"], true);
        // Individual kill switches override `--unified-gi`, and `--no-unified-gi` restores baseline.
        let ugi_no_uw = parse(&["--unified-gi", "--no-underwater-gi-atten"]);
        assert!(ugi_no_uw.look.radiance_cache && !ugi_no_uw.look.underwater_gi_atten);
        let ugi_no_hr = parse(&["--unified-gi", "--no-hybrid-reflect"]);
        assert!(ugi_no_hr.look.radiance_cache && !ugi_no_hr.look.hybrid_reflect && ugi_no_hr.look.rail_lighting);
        assert!(!parse(&["--no-hybrid-reflect", "--unified-gi"]).look.hybrid_reflect);
        let ugi_no_rail = parse(&["--unified-gi", "--no-train-platform-light"]);
        assert!(ugi_no_rail.look.radiance_cache && ugi_no_rail.look.hybrid_reflect && !ugi_no_rail.look.rail_lighting);
        assert!(!parse(&["--no-rail-lighting", "--unified-gi"]).look.rail_lighting);
        assert!(parse(&["--train-platform-light"]).look.rail_lighting);
        let ugi_off = parse(&["--unified-gi", "--no-unified-gi"]);
        assert!(
            !ugi_off.look.radiance_cache
                && !ugi_off.look.underwater_gi_atten
                && !ugi_off.look.hybrid_reflect
                && !ugi_off.look.rail_lighting
        );

        // `--realtime-gi` bundles `--unified-gi` + `--rt-gi` (Lumen-style hybrid per-pixel 1st-bounce + DDGI multi-bounce),
        // stays strictly opt-in on all `--quality` tiers & plain runs, is ON by default in `--play-look`,
        // and honors every individual `--no-*` kill switch.
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"]] {
            let a = parse(line);
            assert!(!a.look.lighting.rt_gi && !a.look.radiance_cache, "baseline must keep realtime-gi off: {line:?}");
        }
        let play_default = parse(&["--play-look"]);
        assert!(
            play_default.look.lighting.rt_gi
                && play_default.look.radiance_cache
                && play_default.look.underwater_gi_atten
                && play_default.look.rt_local_lights
                && play_default.look.hybrid_reflect
                && play_default.look.rail_lighting
                && play_default.look.rt_refine
        );
        let play_off = parse(&["--play-look", "--no-realtime-gi"]);
        assert!(
            !play_off.look.lighting.rt_gi
                && !play_off.look.radiance_cache
                && !play_off.look.underwater_gi_atten
                && !play_off.look.hybrid_reflect
                && !play_off.look.rail_lighting
        );
        let rgi = parse(&["--realtime-gi"]);
        assert!(
            rgi.look.lighting.rt_gi
                && rgi.look.radiance_cache
                && rgi.look.underwater_gi_atten
                && rgi.look.rt_local_lights
                && rgi.look.hybrid_reflect
                && rgi.look.rail_lighting
        );
        assert!(eo_render::rt_scene::rt_canopy() && eo_render::rt_scene::rt_underground() && eo_render::rt_scene::rt_emissive_bounce());
        assert_eq!(lighting_json(&rgi)["rt_gi"], true);
        assert_eq!(lighting_json(&rgi)["radiance_cache"], true);
        // Individual kill switches override `--realtime-gi` in either argument order.
        assert!(!parse(&["--realtime-gi", "--no-rt-gi"]).look.lighting.rt_gi);
        assert!(parse(&["--realtime-gi", "--no-rt-gi"]).look.radiance_cache);
        assert!(!parse(&["--no-rt-gi", "--realtime-gi"]).look.lighting.rt_gi);
        assert!(!parse(&["--realtime-gi", "--no-radiance-cache"]).look.radiance_cache);
        assert!(parse(&["--realtime-gi", "--no-radiance-cache"]).look.lighting.rt_gi);
        assert!(!parse(&["--realtime-gi", "--no-underwater-gi-atten"]).look.underwater_gi_atten);
        assert!(!parse(&["--realtime-gi", "--no-hybrid-reflect"]).look.hybrid_reflect);
        assert!(!parse(&["--realtime-gi", "--no-rt-local-lights"]).look.rt_local_lights);
        assert!(!parse(&["--realtime-gi", "--no-rail-lighting"]).look.rail_lighting);
        let rgi_no_ugi = parse(&["--realtime-gi", "--no-unified-gi"]);
        assert!(rgi_no_ugi.look.lighting.rt_gi && !rgi_no_ugi.look.radiance_cache && !rgi_no_ugi.look.hybrid_reflect);
        // `--no-realtime-gi` restores baseline identically, and `--rt-dynamic-lights` / `--rt-screen-trace` / `--rt-emissive-bounce` parse cleanly.
        let rgi_off = parse(&["--realtime-gi", "--no-realtime-gi"]);
        assert!(same(&rgi_off, &parse(&[])));
        assert!(same(&parse(&["--rt-dynamic-lights", "--no-rt-dynamic-lights"]), &parse(&[])));
        assert!(same(&parse(&["--rt-screen-trace", "--no-rt-screen-trace"]), &parse(&[])));
        assert!(same(&parse(&["--rt-emissive-bounce", "--no-rt-emissive-bounce"]), &parse(&[])));
        assert!(!eo_render::rt_scene::rt_emissive_bounce_resolved(&["--rt-emissive-bounce", "--no-rt-emissive-bounce"], false));
        assert!(eo_render::rt_scene::rt_emissive_bounce_resolved(&["--rt-emissive-bounce"], false));
        assert!(!eo_render::rt_scene::rt_emissive_bounce_resolved(&["--realtime-gi", "--no-rt-emissive-bounce"], true));
        assert!(!eo_render::rt_gi::resolve_rt_screen_trace(&["--realtime-gi", "--no-rt-screen-trace"], true));
        assert!(eo_render::rt_gi::resolve_rt_screen_trace(&["--realtime-gi"], true));
        let play_rgi = parse(&["--play-look", "--realtime-gi"]);
        assert!(play_rgi.look.lighting.rt_gi && play_rgi.look.radiance_cache && play_rgi.look.hybrid_reflect && play_rgi.look.rt_refine);
        // Reset global rt_canopy / rt_underground to default after test.
        let _ = parse(&[]);
    }

    /// (`--realtime-pt`, `--pt-restir-di`, `--restir-gi`, `--sharc`, `--pt-specular`, `--pt-reference`)
    /// strictly opt-in on every tier and `--play-look`; honors every individual kill switch.
    #[test]
    fn realtime_pt_is_opt_in_and_honors_kill_switches() {
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"], &["--play-look"]] {
            let a = parse(line);
            let l = a.look.lighting;
            assert!(
                !l.path_trace && !l.pt_restir_di && !l.sharc && !l.restir_gi && !l.pt_specular && !l.pt_reference,
                "baseline must keep realtime-pt off: {line:?}"
            );
        }
        let pt = parse(&["--realtime-pt"]);
        assert!(
            pt.look.lighting.path_trace
                && pt.look.lighting.pt_restir_di
                && pt.look.lighting.sharc
                && pt.look.lighting.restir_gi
                && pt.look.lighting.pt_specular
                && !pt.look.lighting.pt_reference
                && pt.look.rt_shadows
                && pt.look.rt_local_lights
                && pt.look.rt_refine
        );
        assert_eq!(lighting_json(&pt)["pt_restir_di"], true);
        assert_eq!(lighting_json(&pt)["sharc"], true);
        assert_eq!(lighting_json(&pt)["restir_gi"], true);
        assert_eq!(lighting_json(&pt)["pt_specular"], true);
        assert!(!parse(&["--realtime-pt", "--no-pt-restir-di"]).look.lighting.pt_restir_di);
        assert!(!parse(&["--no-pt-restir-di", "--realtime-pt"]).look.lighting.pt_restir_di);
        assert!(!parse(&["--realtime-pt", "--no-sharc"]).look.lighting.sharc);
        assert!(!parse(&["--realtime-pt", "--no-restir-gi"]).look.lighting.restir_gi);
        assert!(!parse(&["--realtime-pt", "--no-pt-specular"]).look.lighting.pt_specular);
        let pt_off = parse(&["--realtime-pt", "--no-realtime-pt"]);
        assert!(
            !pt_off.look.lighting.path_trace
                && !pt_off.look.lighting.pt_restir_di
                && !pt_off.look.lighting.sharc
                && !pt_off.look.lighting.restir_gi
                && !pt_off.look.lighting.pt_specular
        );
        let pt_ref = parse(&["--pt-reference"]);
        assert!(
            pt_ref.look.lighting.pt_reference
                && pt_ref.look.lighting.path_trace
                && pt_ref.look.lighting.pt_restir_di
                && pt_ref.look.lighting.pt_specular
                && !pt_ref.look.lighting.sharc
                && !pt_ref.look.lighting.restir_gi
        );
        assert!(!parse(&["--pt-reference", "--no-pt-reference"]).look.lighting.pt_reference);
    }

    /// (`--restir-di` / `--megalights`) on by default in `--play` / `--play-look`, opt-in in
    /// plain tiers & `--bench`; auto-enables `rt_local_lights` unless `--no-rt-local-lights` is
    /// given; last switch wins across both aliases.
    #[test]
    fn restir_di_and_megalights_are_opt_in() {
        for line in [
            &[][..],
            &["--quality", "low"],
            &["--quality", "medium"],
            &["--quality", "high"],
            &["--quality", "hyper"],
            &["--bench"],
        ] {
            let a = parse(line);
            assert!(!a.look.restir_di, "restir_di must default off outside play-look: {line:?}");
            assert_eq!(lighting_json(&a)["restir_di"], false, "{line:?}");
        }
        for line in [&["--play-look"][..], &["--play-look", "--quality", "hyper"]] {
            let a = parse(line);
            assert!(a.look.restir_di, "restir_di defaults on in play-look: {line:?}");
            assert_eq!(lighting_json(&a)["restir_di"], true, "{line:?}");
        }
        for flag in ["--restir-di", "--megalights"] {
            let a = parse(&[flag]);
            assert!(a.look.restir_di, "{flag} enables restir_di");
            assert!(a.look.rt_local_lights, "{flag} auto-enables rt_local_lights");
            assert_eq!(lighting_json(&a)["restir_di"], true);
            let no_ll = parse(&[flag, "--no-rt-local-lights"]);
            assert!(no_ll.look.restir_di && !no_ll.look.rt_local_lights, "{flag} honors --no-rt-local-lights");
            let no_ll_first = parse(&["--no-rt-local-lights", flag]);
            assert!(no_ll_first.look.restir_di && !no_ll_first.look.rt_local_lights, "--no-rt-local-lights before {flag}");
        }
        // Last switch wins across `--restir-di`, `--no-restir-di`, `--megalights`, `--no-megalights`.
        assert!(!parse(&["--restir-di", "--no-restir-di"]).look.restir_di);
        assert!(!parse(&["--megalights", "--no-megalights"]).look.restir_di);
        assert!(!parse(&["--restir-di", "--no-megalights"]).look.restir_di);
        assert!(!parse(&["--megalights", "--no-restir-di"]).look.restir_di);
        assert!(parse(&["--no-restir-di", "--restir-di"]).look.restir_di);
        assert!(parse(&["--no-megalights", "--megalights"]).look.restir_di);
        assert!(parse(&["--no-restir-di", "--megalights"]).look.restir_di);
        assert!(parse(&["--no-megalights", "--restir-di"]).look.restir_di);
        assert_eq!(lighting_json(&parse(&["--restir-di", "--no-restir-di"]))["restir_di"], false);
        assert!(parse(&["--play-look", "--restir-di"]).look.restir_di);
        assert!(!parse(&["--play-look", "--no-restir-di"]).look.restir_di);
        assert!(!parse(&["--play-look", "--no-megalights"]).look.restir_di);
        // Reset global rt_scene wanted state after test.
        let _ = parse(&[]);
    }

    #[test]
    fn pbr_lighting_preserves_explicit_limits() {
        use eo_render::brdf::PbrFeatures;
        let on = parse(&["--advanced-pbr", "--pbr-lighting", "--rt-shadows"]);
        assert!(on.look.pbr.has(PbrFeatures::LIGHTING) && on.look.pbr.maps());
        assert!(on.look.soft_shadows && on.look.ao && on.look.ao_albedo && on.look.sky.contact);
        assert!(on.look.sky.lamp_bounce && on.look.sky.god_rays && on.look.rt_shadows);
        assert_ne!(on.look.nature & eo_render::look::NATURE_FOLIAGE, 0);
        assert!(on.look.lighting.ground_bounce && on.look.lighting.lit_fog > 0);
        let limited = parse(&["--pbr-lighting", "--no-soft-shadows", "--no-ao", "--no-contact-shadows", "--no-god-rays"]);
        assert!(!limited.look.ao && !limited.look.soft_shadows && !limited.look.sky.contact && !limited.look.sky.god_rays);
        assert!(same(&parse(&[]), &parse(&["--pbr-lighting", "--no-pbr-lighting"])));
    }

    #[test]
    fn advanced_pbr_is_opt_in_and_reversible() {
        use eo_render::brdf::PbrFeatures as Pbr;
        for args in [&[][..], &["--play-look"], &["--quality","hyper"], &["--advanced-pbr","--no-advanced-pbr"]] {
            let a = parse(args);
            assert_eq!(a.look.pbr, Pbr(0));
            assert!(!a.look.ms_ggx);
        }
        let a = parse(&["--advanced-pbr","--no-pbr-coat","--no-ms-ggx"]);
        assert_eq!(a.look.pbr, Pbr(Pbr::ALL & !Pbr::COAT));
        assert!(!a.look.ms_ggx);
        let a = parse(&["--advanced-pbr","--no-gltf-materials"]);
        assert_eq!(a.look.pbr, Pbr(Pbr::ROUGH_DIFFUSE | Pbr::SPECULAR_AA));
        let disabled = parse(&["--advanced-pbr","--no-pbr-specular-aa","--no-pbr-subsurface","--no-pbr-compression"]);
        assert!(!disabled.look.pbr.has(Pbr::SPECULAR_AA | Pbr::SUBSURFACE));
        assert!(disabled.look.pbr.has(Pbr::SKIP_COMPRESSION));
        assert!(a.look.ms_ggx);
        assert_eq!(parse(&["--gltf-materials"]).look.pbr, Pbr(Pbr::GLTF));
        let play = crate::play::parse_play_for_test(&[
            "--play".into(), "--advanced-pbr".into(), "--no-pbr-maps-cache".into(),
        ]).unwrap();
        assert!(play.no_pbr_maps_cache && play.look.ms_ggx);
        assert_eq!(play.look.pbr, Pbr(Pbr::ALL));
        let factors = parse(&["--advanced-pbr", "--no-pbr-maps"]).look.pbr;
        assert!(factors.materials() && !factors.maps());
        assert!(parse(&["--gltf-materials", "--no-pbr-maps", "--pbr-maps"]).look.pbr.maps());
    }

    /// (`--ms-ggx`, SU1) off on every tier and the play look; the switch and its `--no-` form parse, the last wins.
    #[test]
    fn ms_ggx_is_opt_in() {
        for line in [&[][..], &["--quality", "hyper"], &["--play-look"], &["--play-look", "--quality", "hyper"]] {
            assert!(!parse(line).look.ms_ggx, "{line:?}");
        }
        assert!(parse(&["--play-look", "--ms-ggx"]).look.ms_ggx);
        assert!(!parse(&["--ms-ggx", "--no-ms-ggx"]).look.ms_ggx);
        assert!(parse(&["--no-ms-ggx", "--ms-ggx"]).look.ms_ggx);
        assert_eq!(lighting_json(&parse(&["--play-look", "--ms-ggx"]))["ms_ggx"], true);
    }

    /// (`--ground-contact-blend`) off on every tier and the play look; the switch and its `--no-`
    /// form parse, the last wins, and `--connect` takes both.
    #[test]
    fn ground_contact_blend_is_opt_in() {
        for line in [&[][..], &["--quality", "hyper"], &["--play-look"], &["--play-look", "--quality", "hyper"]] {
            assert!(!parse(line).look.ground_contact_blend, "{line:?}");
        }
        assert!(parse(&["--play-look", "--ground-contact-blend"]).look.ground_contact_blend);
        assert!(!parse(&["--ground-contact-blend", "--no-ground-contact-blend"]).look.ground_contact_blend);
        assert!(parse(&["--no-ground-contact-blend", "--ground-contact-blend"]).look.ground_contact_blend);
        assert_eq!(lighting_json(&parse(&["--play-look", "--ground-contact-blend"]))["ground_contact_blend"], true);
        assert_eq!(lighting_json(&parse(&["--play-look"]))["ground_contact_blend"], false);
        assert!(crate::net::parse_connect_for_test(&["--connect", "local", "--ground-contact-blend", "--no-ground-contact-blend"].map(String::from)).is_ok());
    }

    /// (`--micro-shadow`) off on every tier and the play look; the switch and its `--no-` form parse, the last wins.
    #[test]
    fn micro_shadow_is_opt_in() {
        for line in [&[][..], &["--quality", "hyper"], &["--play-look"], &["--play-look", "--quality", "hyper"]] {
            assert!(!parse(line).look.micro_shadow, "{line:?}");
        }
        assert!(parse(&["--play-look", "--micro-shadow"]).look.micro_shadow);
        assert!(!parse(&["--micro-shadow", "--no-micro-shadow"]).look.micro_shadow);
        assert!(parse(&["--no-micro-shadow", "--micro-shadow"]).look.micro_shadow);
        assert_eq!(lighting_json(&parse(&["--play-look", "--micro-shadow"]))["micro_shadow"], true);
        assert_eq!(lighting_json(&parse(&["--play-look"]))["micro_shadow"], false);
        assert!(crate::net::parse_connect_for_test(&["--connect", "local", "--micro-shadow", "--no-micro-shadow"].map(String::from)).is_ok());
    }

    /// (`--kit-scan-gaps`, SU2) off on every tier and the play look; the last of the pair wins.
    #[test]
    fn kit_scan_gaps_is_opt_in() {
        for line in [&[][..], &["--quality", "hyper"], &["--play-look"]] {
            assert!(!parse(line).look.kit_scan_gaps, "{line:?}");
        }
        assert!(parse(&["--play-look", "--kit-scan-gaps"]).look.kit_scan_gaps);
        assert!(!parse(&["--kit-scan-gaps", "--no-kit-scan-gaps"]).look.kit_scan_gaps);
        assert_eq!(lighting_json(&parse(&["--play-look", "--kit-scan-gaps"]))["kit_scan_gaps"], true);
    }

    #[test]
    fn audio_cues_are_off_on_every_tier_and_the_play_look() {
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"], &["--play-look"], &["--play-look", "--quality", "hyper"], &["--npc-life", "--supermarket"]] {
            assert!(!parse(line).audio_cues, "{line:?}");
        }
        assert!(parse(&["--audio-cues", "--quality", "hyper"]).audio_cues, "a tier does not undo it");
        assert!(!parse(&["--audio-cues", "--no-audio-cues"]).audio_cues);
        assert_eq!(lighting_json(&parse(&["--audio-cues"]))["audio_cues"], true);
    }

    #[test]
    fn npc_life_is_off_on_every_tier_and_the_play_look_until_round3() {
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"]] {
            assert_eq!(parse(line).npc, NpcLifeOptions::OFF, "{line:?}");
        }
        // `--play-look` promotes `--npc-hero` (not `--npc-life`); `--no-npc-hero` restores OFF.
        for line in [&["--play-look"][..], &["--play-look", "--quality", "hyper"], &["--play-look", "--play-round3", "--no-npc-life"]] {
            let npc = parse(line).npc;
            assert!(!npc.any_sim() && !npc.props && !npc.dogs(), "residents off on {line:?}");
            assert_eq!(npc.mask(), NPC_HERO_MASK, "hero on by default in play-look {line:?}");
        }
        assert_eq!(parse(&["--play-look", "--no-npc-hero"]).npc, NpcLifeOptions::OFF);
        // (the blind review's round 3) the residents come with `--play-round3` alongside the hero renderer.
        for line in [&["--play-look", "--play-round3"][..], &["--play-look", "--quality", "hyper", "--play-round3"]] {
            let npc = parse(line).npc;
            assert_eq!(npc.mask(), NPC_LIFE_SIM_MASK | NPC_HERO_MASK, "{line:?}");
            assert!(npc.dogs(), "{line:?}");
        }
        assert_eq!(parse(&["--play-look", "--play-round3", "--no-npc-hero"]).npc, NpcLifeOptions::life(true));
        let a = parse(&["--play-look", "--play-round3", "--npc-hero", "--no-npc-dogs"]);
        assert_eq!(a.npc.mask(), NPC_HERO_MASK | NPC_LIFE_SIM_MASK, "the play look keeps the hero renderer");
        assert!(!a.npc.dogs(), "and --no-npc-dogs");
        assert_eq!(parse(&["--quality", "hyper", "--npc-life"]).npc, NpcLifeOptions::life(true));
        assert_eq!(parse(&["--npc-life", "--quality", "high"]).npc.mask(), NPC_LIFE_SIM_MASK, "a tier does not undo it");
        assert_eq!(parse(&["--npc-life", "--no-npc-life"]).npc, NpcLifeOptions::OFF);
        assert_eq!(NpcLifeOptions::from_mask(NPC_LIFE_SIM_MASK).mask(), NPC_LIFE_SIM_MASK);
        // (`--no-npc-dogs`) the skinned dogs come with the residents; the switch keeps the box dog in either order.
        assert!(parse(&["--npc-life"]).npc.dogs());
        assert!(!parse(&["--npc-life", "--no-npc-dogs"]).npc.dogs());
        assert!(!parse(&["--no-npc-dogs", "--npc-life"]).npc.dogs());
        assert!(parse(&["--no-npc-dogs", "--npc-life", "--npc-dogs"]).npc.dogs());
        assert!(!parse(&["--npc-dogs"]).npc.dogs(), "no dogs without the residents");
        // (`--pigeons`) off on every tier and in the play look unless `--play-round3`; the last form wins.
        for line in [&[][..], &["--quality", "low"], &["--quality", "high"], &["--quality", "hyper"], &["--play-look"], &["--play-look", "--play-round3", "--no-pigeons"]] {
            assert!(!parse(line).pigeons, "{line:?}");
            assert!(!parse(line).crows, "{line:?}");
        }
        assert!(parse(&["--play-look", "--play-round3"]).pigeons);
        assert!(parse(&["--pigeons", "--quality", "hyper"]).pigeons, "a tier does not undo it");
        assert!(!parse(&["--pigeons", "--no-pigeons"]).pigeons);
        assert!(parse(&["--crows", "--quality", "hyper"]).crows, "a tier does not undo --crows");
        assert!(!parse(&["--crows", "--no-crows"]).crows);
        // (`--no-animal-sounds`) the animals' sounds follow them (on) unless switched off; the last form wins.
        assert!(parse(&[]).animal_sounds && parse(&["--quality", "low"]).animal_sounds);
        assert!(!parse(&["--pigeons", "--no-animal-sounds"]).animal_sounds);
        assert!(parse(&["--no-animal-sounds", "--animal-sounds"]).animal_sounds);
    }

    #[test]
    fn human_motions_use_the_original_bind_and_preserve_simulation_switches() {
        let original = parse(&["--human-generator", "37"]);
        let cast = parse(&["--human-generator", "37", "--human-motions"]);
        assert!(!original.npc.human_motions);
        assert!(cast.npc.human_motions && !cast.npc.human_skeleton);
        assert_eq!(cast.npc.mask(), original.npc.mask());
        assert!(!parse(&["--human-motions", "--no-human-generator"]).npc.human_motions);
        assert!(!parse(&["--human-generator", "--human-motions", "--no-human-motions"]).npc.human_motions);
        let shared = parse(&["--human-generator", "--shared-skeleton", "--human-motions"]);
        assert!(shared.npc.human_skeleton && !shared.npc.human_motions);
    }

    #[test]
    fn human_proportions_require_a_fitted_generator_and_respect_the_last_switch() {
        let cast = ["--human-generator", "37", "--human-body"];
        assert!(!parse(&cast).npc.human_proportions);
        assert!(!parse(&["--human-proportions"]).npc.human_proportions);
        assert!(!parse(&["--human-generator", "37", "--no-human-body", "--human-proportions"]).npc.human_proportions);
        let on = parse(&[&cast[..], &["--human-proportions"]].concat());
        assert!(on.npc.human_proportions);
        assert_eq!(parse(&cast).npc.mask(), on.npc.mask());
        assert!(!parse(&[&cast[..], &["--human-proportions", "--no-human-proportions"]].concat()).npc.human_proportions);
    }

    #[test]
    fn human_recipes_preserve_generator_seed_and_simulation() {
        let single = parse(&["--human-generator", "37", "--human-body"]);
        let cast = parse(&["--human-generator", "37", "--human-body", "--human-recipes"]);
        assert!(!single.npc.human_recipes);
        assert!(cast.npc.human_recipes);
        assert_eq!(cast.npc.human_generator, Some(37));
        assert_eq!(single.npc.mask(), cast.npc.mask());
        assert!(!parse(&["--human-recipes"]).npc.human_recipes);
        assert_eq!(single.npc, parse(&[
            "--human-generator", "37", "--human-body", "--human-recipes", "--no-human-recipes",
        ]).npc);
    }

    #[test]
    fn human_generator_body_is_opt_in_and_does_not_change_the_seed_or_life_mask() {
        let prior = parse(&["--human-generator", "17", "--npc-life"]);
        let next = parse(&["--human-body", "--human-generator", "17", "--npc-life"]);
        use eo_agents::humans::BodyStyle;
        assert_eq!(prior.npc.human_body, BodyStyle::Original);
        assert_eq!(next.npc.human_body, BodyStyle::Fitted);
        assert_eq!(parse(&["--human-generator", "--human-training"]).npc.human_body, BodyStyle::Training);
        assert_eq!(parse(&["--human-generator", "--human-training", "--no-human-training"]).npc.human_body, BodyStyle::Fitted);
        let sculpt = parse(&["--human-sculpt", "--human-body", "--human-generator", "17", "--npc-life"]);
        assert_eq!(sculpt.npc.human_body, BodyStyle::Sculpted);
        let detail = parse(&["--human-generator", "17", "--human-closeup", "--human-sculpt", "--human-training"]);
        assert_eq!(detail.npc.human_body, BodyStyle::CloseupTraining);
        assert_eq!(detail.npc.human_generator, Some(17));
        assert_eq!(parse(&["--human-generator", "--human-sculpt", "--human-training", "--human-closeup", "--no-human-closeup"]).npc.human_body, BodyStyle::SculptedTraining);
        assert_eq!(parse(&["--human-generator", "--human-body", "--human-sculpt", "--human-closeup"]).npc.human_body, BodyStyle::Closeup);
        assert_eq!(parse(&["--human-generator", "--human-closeup", "--no-human-sculpt", "--human-body"]).npc.human_body, BodyStyle::Fitted);
        assert_eq!(sculpt.npc.mask(), next.npc.mask());
        assert_eq!(parse(&["--human-generator", "--human-training", "--human-sculpt"]).npc.human_body, BodyStyle::SculptedTraining);
        assert_eq!(parse(&["--human-generator", "--human-sculpt", "--human-training", "--no-human-sculpt"]).npc.human_body, BodyStyle::Training);
        assert_eq!(parse(&["--human-generator", "--human-sculpt", "--no-human-body"]).npc.human_body, BodyStyle::Original);
        assert_eq!(prior.npc.mask(), next.npc.mask());
        assert_eq!(next.npc.human_generator, Some(17));
        assert_eq!(parse(&["--human-body", "--human-generator", "17", "--no-human-body", "--npc-life"]).npc, prior.npc);
        assert_eq!(parse(&["--human-body", "--no-human-generator"]).npc, NpcLifeOptions::OFF);
    }

    #[test]
    fn shared_skeleton_is_opt_in_with_the_generator_and_changes_no_life_bit() {
        let prior = parse(&["--human-generator", "17", "--human-body", "--npc-life"]);
        let next = parse(&["--human-generator", "17", "--human-body", "--npc-life", "--shared-skeleton"]);
        assert!(!prior.npc.human_skeleton);
        assert!(next.npc.human_skeleton);
        assert_eq!(prior.npc.mask(), next.npc.mask());
        assert_eq!(prior.npc.human_body, next.npc.human_body);
        assert_eq!(parse(&["--human-generator", "--shared-skeleton", "--no-shared-skeleton"]).npc, parse(&["--human-generator"]).npc);
        // Without the generator there is no cast to put on it.
        assert_eq!(parse(&["--shared-skeleton"]).npc, NpcLifeOptions::OFF);
    }

    #[test]
    fn metahuman_actor_is_opt_in_and_reversible() {
        let a = parse(&["--metahuman-actor", "local"]);
        assert_eq!(a.metahuman_actor, Some(ActorSource::Directory("local".into())));
        assert_eq!(a.npc, parse(&[]).npc);
        let normal = ["--play-look", "--human-generator", "17", "--human-body"];
        let opt = [normal.as_slice(), &["--metahuman-actor"]].concat();
        assert_eq!(parse(&normal).npc, parse(&opt).npc);
        let base = parse(&["--human-generator", "17", "--player-dna", "3"]);
        let off = parse(&["--human-generator", "17", "--player-dna", "3", "--metahuman-actor", "none", "--no-metahuman-actor"]);
        assert_eq!(base.npc, off.npc);
        assert_eq!(base.player_dna, off.player_dna);
        assert_eq!(off.metahuman_actor, None);
        assert_eq!(parse(&["--metahuman-actor", "local", "--no-metahuman-actor"]).npc, parse(&[]).npc);
        assert!(crate::parse_args_from(&["--metahuman-actor".into(), "".into()]).is_err());
        assert_eq!(parse(&["--metahuman-actor", "--play-look"]).metahuman_actor, Some(ActorSource::External));
        assert_eq!(parse(&["--metahuman-actor", "--no-metahuman-actor"]).npc, parse(&[]).npc);
        assert_eq!(parse(&["--metahuman-actor", "explicit", "--metahuman-actor"]).metahuman_actor, Some(ActorSource::External));
        assert_eq!(parse(&["--metahuman-actor", "--metahuman-actor", "explicit"]).metahuman_actor,
                   Some(ActorSource::Directory("explicit".into())));
    }

    #[test]
    fn metahuman_fit_is_independent_and_reversible() {
        let args = parse(&["--metahuman-fit", "measurements", "--metahuman-actor", "source"]);
        assert_eq!(args.metahuman_fit, Some(ActorSource::Directory("measurements".into())));
        assert_eq!(args.metahuman_actor, Some(ActorSource::Directory("source".into())));
        let base = ["--metahuman-actor", "--metahuman-fit"];
        assert_eq!(parse(&base).metahuman_fit, Some(ActorSource::External));
        for off in ["--no-metahuman-fit", "--no-metahuman-actor"] {
            let a = parse(&[base[0], base[1], off]);
            assert!(a.metahuman_fit.is_none());
            assert_eq!(a.metahuman_actor.is_some(), off == "--no-metahuman-fit");
        }
        assert!(crate::parse_args_from(&["--metahuman-fit".into(), " ".into()]).is_err());
    }

    #[test]
    fn resident_variants_require_a_fitted_population() {
        let cast = ["--human-generator", "17", "--human-body", "--npc-hero", "--people-portrait",
            "--human-recipes", "--human-proportions", "--metahuman-crowd", "local"];
        let configured = |off: &str| parse(&[&cast[..], &["--resident-variants", off]].concat()).npc;
        let baseline = parse(&cast).npc;
        assert!(!baseline.resident_variants);
        let mut fitted = configured("--people-portrait");
        assert!(fitted.resident_variants);
        fitted.resident_variants = false;
        assert_eq!(fitted, baseline);
        for flag in ["--no-resident-variants", "--no-human-recipes", "--no-human-proportions",
                     "--no-people-portrait", "--no-metahuman-crowd"] {
            assert!(!configured(flag).resident_variants, "{flag}");
        }
    }

    #[test]
    fn metahuman_crowd_is_independent_and_reversible() {
        let ordinary = parse(&["--human-generator", "17", "--human-body"]);
        assert!(ordinary.metahuman_crowd.is_none());
        let crowd = parse(&["--metahuman-crowd", "local", "--human-generator", "17", "--human-body"]);
        let local = Some(ActorSource::Directory("local".into()));
        assert_eq!(crowd.metahuman_crowd, local);
        assert!(crowd.metahuman_actor.is_none() && crowd.metahuman_fit.is_none());
        assert_eq!(crowd.npc, ordinary.npc);

        let all = ["--human-generator", "--human-body", "--metahuman-actor", "cast",
                   "--metahuman-fit", "fit", "--metahuman-crowd", "local"];
        let combined = parse(&all);
        assert_eq!(combined.metahuman_crowd, local);
        let off = parse(&[all.as_slice(), &["--no-metahuman-crowd"]].concat());
        assert!(off.metahuman_crowd.is_none());
        assert_eq!(off.metahuman_actor, combined.metahuman_actor);
        assert_eq!(off.metahuman_fit, combined.metahuman_fit);
        assert_eq!(off.npc, combined.npc);
        let crowd_only = parse(&[all.as_slice(), &["--no-metahuman-actor"]].concat());
        assert_eq!(crowd_only.metahuman_crowd, local);
        assert!(crowd_only.metahuman_actor.is_none() && crowd_only.metahuman_fit.is_none());
        let restored = parse(&[all.as_slice(), &["--no-metahuman-crowd", "--metahuman-crowd"]].concat());
        assert_eq!(restored.metahuman_crowd, Some(ActorSource::External));
        assert!(crate::parse_args_from(&["--metahuman-crowd".into(), " ".into()]).is_err());
    }

    #[test]
    fn metahuman_crowd_checks_roots_and_generator_requirements() {
        let repo = std::path::Path::new("game");
        let source = ActorSource::External;
        assert_eq!(source.resolve_with(METAHUMAN_CROWD, None, Some(repo)).unwrap(), repo.join("external/metahuman-crowd"));
        assert_eq!(source.resolve_with(METAHUMAN_CROWD, Some("private".into()), None).unwrap(), std::path::Path::new("private"));
        let disabled = source.resolve_with(METAHUMAN_CROWD, None, None).unwrap_err().to_string();
        assert!(disabled.contains("EO_METAHUMAN_CROWD") && disabled.contains("--no-external"));
        let explicit = ActorSource::Directory(std::env::current_exe().unwrap());
        assert_eq!(explicit.resolve_with(METAHUMAN_CROWD, Some("private".into()), None).unwrap(), std::env::current_exe().unwrap());
        for flags in [&[][..], &["--human-generator"], &["--human-generator", "--human-body", "--no-human-body"]] {
            let err = explicit.crowd_root(repo, parse(flags).npc).unwrap_err().to_string();
            assert!(err.contains("--human-generator --human-body"));
        }
        let npc = parse(&["--human-generator", "--human-body"]).npc;
        let missing = explicit.crowd_root(repo, npc).unwrap_err().to_string();
        assert!(missing.contains("--metahuman-crowd: missing cast.json"));
    }

    #[test]
    fn metahuman_crowd_falls_back_only_for_an_absent_optional_pack() {
        let dir = std::env::temp_dir().join(format!("eo-optional-crowd-{}", std::process::id()));
        let set = dir.join("external/metahuman-crowd");
        let npc = parse(&["--human-generator", "--human-body"]).npc;
        let source = ActorSource::External;
        let load = || source.crowd_root_with(npc, None, Some(&dir));
        assert_eq!(load().unwrap(), None);
        assert!(source.crowd_root_with(npc, None, None).is_err());
        assert!(source.crowd_root_with(npc, Some(set.clone().into_os_string()), Some(&dir)).is_err());
        assert!(ActorSource::Directory(set.clone()).crowd_root_with(npc, None, Some(&dir)).is_err());
        std::fs::create_dir_all(&set).unwrap();
        let partial = load();
        std::fs::remove_dir(&set).unwrap();
        std::fs::remove_dir(dir.join("external")).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        assert!(partial.unwrap_err().to_string().contains("missing cast.json"));
    }

    #[test]
    fn metahuman_actor_path_precedence() {
        let set = eo_data::external::METAHUMAN_ACTOR;
        let repo = std::path::Path::new("game");
        assert_eq!(set.resolve(Some("private".into()), Some(repo)), Some("private".into()));
        assert_eq!(set.resolve(Some("private".into()), None), Some("private".into()));
        assert_eq!(set.resolve(Some("".into()), Some(repo)), Some(repo.join("external/metahuman-actor")));
        assert_eq!(set.resolve(None, None), None);
        assert!(!eo_data::external::ALL.contains(&set));
        let explicit = ActorSource::Directory("explicit".into());
        assert_eq!(explicit.resolve_with(set, Some("private".into()), None).unwrap(), std::path::Path::new("explicit"));
        assert!(ActorSource::External.resolve_with(set, None, None).unwrap_err().to_string().contains("--no-external"));
        let missing = ActorSource::Directory(std::env::current_exe().unwrap());
        assert!(missing.checked_root(repo).unwrap_err().to_string().contains("missing cast.json"));
    }

    #[test]
    fn human_generator_keeps_simulation_and_explicit_player_choices() {
        let a = parse(&["--npc-life", "--human-generator", "0", "--player-dna", "4"]);
        assert_eq!(a.npc.human_generator, Some(0));
        assert_eq!(a.npc.mask(), NPC_LIFE_SIM_MASK | NPC_PLAYER_DNA_MASK);
        assert_eq!(a.player_dna.as_deref(), Some("4"));
        let a = parse(&["--human-generator", "--no-human-generator-cache"]);
        assert_eq!(a.npc.human_generator, Some(42));
        assert!(a.npc.no_human_cache);
        assert_eq!(parse(&["--human-generator", "1", "--no-human-generator"]).npc, NpcLifeOptions::OFF);
        assert_eq!(parse(&["--human-generator", "--no-human-generator", "--player-dna"]).npc.mask(), NPC_PLAYER_DNA_MASK);
        assert!(crate::parse_args_from(&["--human-generator".into(), "bad".into()]).is_err());
    }

    #[test]
    fn portrait_strands_need_a_live_head_and_disable_independently() {
        let flag = "--strand-hair";
        let off = "--no-strand-hair";
        assert!(!parse(&[flag]).npc.any_hero());
        assert!(!parse(&["--play-look", "--metahuman-actor"]).npc.strand_hair);
        assert!(parse(&["--play-look", "--metahuman-actor", flag]).npc.hero_features().strand_hair);
        assert_eq!(parse(&["--play-look", flag, off]).npc, parse(&["--play-look"]).npc);
        for gate in ["--no-people-live-pose", "--no-people-hair-hq", "--no-people-hd-head"] {
            assert!(!parse(&["--play-look", flag, gate]).npc.strand_hair);
        }
        assert_eq!(parse(&["--player-dna", off]).npc.mask(), NPC_HUMAN_DNA);
        assert_eq!(parse(&["--player-dna", off, flag]).npc.mask(), NPC_PLAYER_DNA_MASK);
    }

    #[test]
    fn portrait_order_needs_live_hair_and_restores_unsorted_draw() {
        let on = "--strand-depth-order";
        let ordinary = parse(&["--play-look", "--metahuman-actor", "--strand-hair"]).npc;
        assert!(!parse(&[on]).npc.any_hero());
        assert!(!ordinary.strand_depth_order);
        assert!(!parse(&["--play-look", on]).npc.strand_depth_order);
        let active = parse(&["--play-look", "--metahuman-actor", "--strand-hair", on]).npc;
        let features = active.hero_features();
        assert!(features.strand_depth_order);
        assert_eq!(eo_render::people_hero::HeroPeopleFeatures::from_bits(features.to_bits()), features);
        assert_eq!(active.mask(), ordinary.mask() | NPC_STRAND_DEPTH_ORDER);
        for gate in ["--no-strand-hair", "--no-people-live-pose", "--no-people-hair-hq", "--no-people-hd-head", "--no-strand-depth-order"] {
            assert_eq!(parse(&["--play-look", on, "--strand-hair", gate]).npc,
                       parse(&["--play-look", "--strand-hair", gate]).npc);
        }
    }

    #[test]
    fn portrait_eye_chart_follows_the_optical_pass() {
        let on = "--people-eye-chart";
        assert!(!parse(&[on]).npc.any_hero());
        let plain = parse(&["--play-look", "--metahuman-actor"]).npc;
        assert!(!plain.eye_chart);
        let active = parse(&["--play-look", "--metahuman-actor", on]).npc;
        assert!(active.hero_features().eye_chart);
        assert_eq!(active.mask(), plain.mask() | NPC_EYE_CHART);
        for gate in ["--no-people-eyes", "--no-people-live-pose", "--no-people-hd-head", "--no-people-eye-chart"] {
            assert_eq!(parse(&["--play-look", on, gate]).npc, parse(&["--play-look", gate]).npc);
        }
    }

    #[test]
    fn people_portrait_preserves_the_play_look_and_needs_live_head_and_hair() {
        let on = "--people-portrait";
        let off = "--no-people-portrait";
        let plain = parse(&["--play-look"]).npc;
        assert!(!plain.people_portrait);
        assert_eq!(parse(&[on]).npc, parse(&[]).npc);
        assert_eq!(parse(&["--play-look", on, off]).npc, plain);
        let active = parse(&["--play-look", off, on]).npc;
        assert_eq!(active.mask(), plain.mask() | NPC_PEOPLE_PORTRAIT);
        let features = active.hero_features();
        assert!(features.people_portrait);
        assert_eq!(eo_render::people_hero::HeroPeopleFeatures::from_bits(features.to_bits()), features);
        for gate in ["--no-people-live-pose", "--no-people-hd-head", "--no-people-hair-hq"] {
            assert_eq!(parse(&["--play-look", on, gate]).npc, parse(&["--play-look", gate]).npc);
        }
    }

    #[test]
    fn people_wardrobe_requires_live_pose_and_keeps_normal_hero_masks() {
        let on = "--people-wardrobe";
        let off = "--no-people-wardrobe";
        let plain = parse(&["--play-look", "--npc-hero"]).npc;
        assert!(plain.live_pose && !plain.people_wardrobe);
        assert_eq!(parse(&["--play-look", "--npc-hero", on, off]).npc, plain);
        let active = parse(&["--play-look", "--npc-hero", off, on]).npc;
        assert_eq!(active.mask(), plain.mask() | NPC_PEOPLE_WARDROBE);
        let features = active.hero_features();
        assert!(features.people_wardrobe);
        assert_eq!(eo_render::people_hero::HeroPeopleFeatures::from_bits(features.to_bits()), features);
        assert_eq!(parse(&["--play-look", on, "--no-people-live-pose"]).npc,
            parse(&["--play-look", "--no-people-live-pose"]).npc);
    }

    #[test]
    fn portrait_inset_requires_live_hd_hero_and_is_opt_in() {
        let flag = "--people-inset-shadows";
        assert!(!parse(&[flag]).npc.any_hero());
        assert!(parse(&["--play-look", flag]).npc.hero_features().inset_shadows);
        assert!(!parse(&["--play-look", flag, "--no-people-hd-head"]).npc.inset_shadows);
        assert!(!parse(&["--play-look", flag, "--no-people-live-pose"]).npc.inset_shadows);
        assert_eq!(parse(&["--play-look", flag, "--no-people-inset-shadows"]).npc.mask(), NPC_HERO_MASK);
        let cast = parse(&["--play-look", "--metahuman-actor", "local", flag]);
        assert!(cast.npc.hero_features().inset_shadows);
        assert_eq!(cast.metahuman_actor, Some(ActorSource::Directory("local".into())));
        let no_cast = parse(&["--play-look", "--metahuman-actor", flag, "--no-metahuman-actor"]);
        assert_eq!(no_cast.metahuman_actor, None);
        assert_eq!(no_cast.npc, parse(&["--play-look", flag]).npc);
        let off = parse(&["--play-look", "--metahuman-actor", flag, "--no-people-inset-shadows"]);
        assert_eq!(off.npc, parse(&["--play-look", "--metahuman-actor"]).npc);
    }

    #[test]
    fn npc_carry_grip_requires_live_poses_and_rolls_back() {
        let on = "--npc-carry-grip";
        assert!(!parse(&[on]).npc.carry_grip);
        assert!(!parse(&["--play-look"]).npc.carry_grip);
        assert!(parse(&[on, "--play-look"]).npc.carry_grip);
        assert!(parse(&["--npc-life", "--npc-hero", on]).npc.carry_grip);
        assert!(!parse(&["--play-look", on, "--no-people-live-pose"]).npc.carry_grip);
        let off = parse(&["--play-look", on, "--no-npc-carry-grip"]);
        assert_eq!(off.npc, parse(&["--play-look"]).npc);
    }

    #[test]
    fn npc_hero_is_on_in_play_look_and_off_on_every_tier() {
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"], &["--npc-life"]] {
            let a = parse(line);
            assert!(!a.npc.any_hero(), "{line:?}");
            assert_eq!(a.player_dna, None, "{line:?}");
        }
        for line in [&["--play-look"][..], &["--play-look", "--quality", "hyper"]] {
            let a = parse(line);
            assert_eq!(a.npc.mask(), NPC_HERO_MASK, "{line:?}");
            assert_eq!(a.player_dna, None, "{line:?}");
        }
        assert_eq!(parse(&["--play-look", "--no-npc-hero"]).npc, NpcLifeOptions::OFF);
        // Granular hero kill switches work on `--play-look` and `--npc-hero`.
        assert_eq!(parse(&["--play-look", "--no-people-sss"]).npc.mask(), NPC_HERO_MASK & !NPC_SSS);
        assert_eq!(parse(&["--play-look", "--no-hero-probe"]).npc.mask(), NPC_HERO_MASK & !NPC_HERO_PROBE);
        assert_eq!(parse(&["--play-look", "--no-people-fur", "--no-people-wrinkles"]).npc.mask(), NPC_HERO_MASK & !(NPC_FUR | NPC_WRINKLES));
        assert_eq!(parse(&["--play-look", "--no-people-sss", "--people-sss"]).npc.mask(), NPC_HERO_MASK);
        let a = parse(&["--quality", "hyper", "--npc-hero"]);
        assert_eq!(a.npc.mask(), NPC_HERO_MASK);
        assert!(a.npc.live_pose && a.npc.sss && a.npc.eyes && !a.npc.portrait_dof && !a.npc.human_dna && !a.npc.any_sim());
        // the portrait focus: its own switch, and only with a hero to focus on.
        assert_eq!(parse(&["--npc-hero", "--portrait-dof"]).npc.mask(), NPC_HERO_MASK | NPC_PORTRAIT_DOF);
        assert_eq!(parse(&["--portrait-dof", "--player-dna"]).npc.mask(), NPC_PLAYER_DNA_MASK | NPC_PORTRAIT_DOF);
        assert_eq!(parse(&["--portrait-dof"]).npc, NpcLifeOptions::OFF);
        assert_eq!(parse(&["--npc-hero", "--portrait-dof", "--no-portrait-dof"]).npc.mask(), NPC_HERO_MASK);
        assert_eq!(parse(&["--npc-hero", "--no-npc-hero"]).npc, NpcLifeOptions::OFF);
        // `--npc-life` and the hero combine in either order.
        assert_eq!(parse(&["--npc-hero", "--npc-life"]).npc.mask(), NPC_HERO_MASK | NPC_LIFE_SIM_MASK);
        assert_eq!(parse(&["--npc-life", "--npc-hero", "--no-npc-life"]).npc.mask(), NPC_HERO_MASK);
        // `--player-dna` with or without an identity.
        let a = parse(&["--player-dna"]);
        assert_eq!((a.npc.mask(), a.player_dna.clone()), (NPC_PLAYER_DNA_MASK, None));
        let a = parse(&["--player-dna", "42", "--npc-hero"]);
        assert_eq!((a.npc.mask(), a.player_dna.as_deref()), (NPC_PLAYER_DNA_MASK | NPC_HERO_MASK, Some("42")));
        let a = parse(&["--player-dna", "--npc-hero"]);
        assert_eq!((a.npc.mask(), a.player_dna.clone()), (NPC_PLAYER_DNA_MASK | NPC_HERO_MASK, None), "a switch after it is not its value");
        let a = parse(&["--player-dna", "7", "--no-player-dna"]);
        assert_eq!((a.npc, a.player_dna), (NpcLifeOptions::OFF, None));
        for m in [NPC_LIFE_SIM_MASK, NPC_HERO_MASK, NPC_PLAYER_DNA_MASK, NPC_PORTRAIT_DOF, NPC_HERO_ALL | NPC_LIFE_SIM_MASK] {
            assert_eq!(NpcLifeOptions::from_mask(m).mask(), m);
        }
    }

    #[test]
    fn medium_is_no_flag() {
        let none = parse(&[]);
        assert!(same(&none, &parse(&["--quality", "medium"])), "--quality medium must give exactly the Args of no flag");
        assert_eq!(none.quality, Quality::Medium);
        assert_eq!(none.look.lighting, LightingOptions::OFF);
        // and among other switches, wherever it stands.
        assert!(same(&parse(&["--bench", "--frames", "30"]), &parse(&["--quality", "medium", "--bench", "--frames", "30"])));
        assert!(same(&parse(&["--bench", "--no-ssr"]), &parse(&["--bench", "--no-ssr", "--quality", "medium"])));
        let t = Quality::Medium.tier();
        // medium is the street look (the owner's approval of 2026-11-20) and nothing else.
        assert_eq!(t, Tier {
            shadow_map: None, ssr: None, contact_shadows: None, sky_quality: None, shadow_slope_bias: None,
            ao: None, shafts: None, bloom: None, grime: Some(1), street_life: None, stand_ins: Some(true),
            surveyed_furniture: Some(true), tree_basins: Some(true), photo_finish: None, facade_clutter: None,
            shop_light: None, car_detail: None, look: None, water_wind: None, water_lean: None,
            aaa_buildings: None, neon_lights: None, wet_surfaces: None, wet_relief: None,
            screen_reflect: None, lamp_streaks: None, street_pbr: None, rear_lamps: None,
            signal_spill: None, vehicle_signal_lights: None, night_photometry: None, lit_rooms: None,
            room_depth: None, office_floors: None, lamp_bounce: None, lamp_units: None, luminaires: None,
            god_rays: None, marine_fog: None,
            tsr: None, taa_polish: None, rcas: None, auto_exposure_v2: None, dof: None, motion_blur: None, bloom_karis: None, motion_vectors: None,
            aniso_16x: None, procedural_aa: None,
            lighting: LightingOptions::OFF,
        });
        assert_eq!((none.look.grime, none.props2.stand_ins, none.props2.surveyed_furniture), (1, true, true), "no flag is the street look");
    }

    #[test]
    fn tiers_expand_as_their_table() {
        let d = parse(&[]);
        let low = parse(&["--quality", "low"]);
        assert_eq!((low.look.shadow_map, low.look.sky.ssr, low.look.sky.contact, low.look.sky.quality), (2048, false, false, 0));
        assert_eq!((low.look.ao, low.look.sky.shafts, low.look.sky.bloom), (false, false, false));
        assert_eq!((d.look.ao, d.look.sky.shafts, d.look.sky.bloom), (true, true, true), "the default draws them");
        assert_eq!(low.look.lighting, LightingOptions::OFF);
        let high = parse(&["--quality", "high"]);
        assert_eq!((high.look.shadow_map, high.look.sky.ssr, high.look.sky.contact, high.look.sky.quality), (d.look.shadow_map, d.look.sky.ssr, d.look.sky.contact, d.look.sky.quality));
        assert_eq!(
            high.look.lighting,
            LightingOptions { cascade_blend: true, far_shadows: 1, ambient_volume: 1, probe_grid: 0, light_shadows: 1, light_shadow_moving: false, headlight_shadows: 2, lit_fog: 1, smooth_time: true, ground_bounce: true, ..LightingOptions::OFF }
        );
        let hyper = parse(&["--quality", "hyper"]);
        assert_eq!((hyper.look.shadow_map, hyper.look.sky.quality), (4096, 2));
        assert_eq!(
            hyper.look.lighting,
            LightingOptions { cascade_blend: true, far_shadows: 2, ambient_volume: 2, probe_grid: 2, light_shadows: 3, light_shadow_moving: true, headlight_shadows: 8, lit_fog: 2, smooth_time: true, ground_bounce: true, ..LightingOptions::OFF }
        );
        assert_eq!(hyper.quality, Quality::Hyper);
        // no tier entry equals a default (it would be a no-op that hides a mistake); the street look's
        // entries against the untiered values (grime 0, the grey proxies, the walk as ported), since
        // the default tier is medium and medium sets them.
        for q in Quality::ALL {
            let t = q.tier();
            assert!(t.shadow_map != Some(d.look.shadow_map) && t.ssr != Some(d.look.sky.ssr) && t.contact_shadows != Some(d.look.sky.contact) && t.sky_quality != Some(d.look.sky.quality), "{q:?}");
            assert!(t.shadow_slope_bias != Some(d.look.shadow_slope_bias), "{q:?}");
            assert!(t.ao != Some(d.look.ao) && t.shafts != Some(d.look.sky.shafts) && t.bloom != Some(d.look.sky.bloom), "{q:?}");
            assert!(t.grime != Some(0), "{q:?}");
            assert!(t.street_life != Some(d.look.street_life), "{q:?}");
            assert!(t.stand_ins != Some(false) && t.surveyed_furniture != Some(false) && t.tree_basins != Some(false), "{q:?}");
            assert!(t.photo_finish != Some(d.look.photo_finish), "{q:?}");
            assert!(t.facade_clutter != Some(d.facade_clutter), "{q:?}");
            assert!(t.shop_light != Some(d.look.sky.shop_light), "{q:?}");
            assert!(t.car_detail != Some(d.car_detail), "{q:?}");
            assert!(t.water_wind != Some(d.look.water_features & eo_render::water::FEAT_WIND != 0), "{q:?}");
            assert!(t.water_lean != Some(d.look.water_parts_off & eo_water::switches::LEAN == 0), "{q:?}");
            assert!(t.aaa_buildings != Some(d.look.aaa_buildings), "{q:?}");
            assert!(t.neon_lights != Some(d.look.sky.neon_lights), "{q:?}");
            assert!(t.wet_surfaces != Some(d.look.sky.wet_surfaces), "{q:?}");
            assert!(t.wet_relief != Some(d.look.sky.wet_relief), "{q:?}");
            assert!(t.screen_reflect != Some(d.look.sky.screen_reflect), "{q:?}");
            assert!(t.lamp_streaks != Some(d.look.sky.lamp_streaks), "{q:?}");
            assert!(t.street_pbr != Some(d.look.street_pbr), "{q:?}");
            assert!(t.rear_lamps != Some(d.look.sky.rear_lamps), "{q:?}");
            assert!(t.signal_spill != Some(d.look.sky.signal_spill), "{q:?}");
            assert!(t.vehicle_signal_lights != Some(d.look.sky.vehicle_signal_lights), "{q:?}");
            assert!(t.night_photometry != Some(d.look.sky.night_photometry), "{q:?}");
            assert!(t.lit_rooms != Some(d.look.sky.lit_rooms), "{q:?}");
            assert!(t.room_depth != Some(d.look.sky.room_depth), "{q:?}");
            assert!(t.office_floors != Some(d.look.sky.office_floors), "{q:?}");
            assert!(t.lamp_bounce != Some(d.look.sky.lamp_bounce), "{q:?}");
            assert!(t.lamp_units != Some(d.look.sky.lamp_units), "{q:?}");
            assert!(t.luminaires != Some(d.look.sky.luminaires), "{q:?}");
            assert!(t.god_rays != Some(d.look.sky.god_rays), "{q:?}");
            assert!(t.marine_fog != Some(d.look.sky.marine_fog), "{q:?}");
            assert!(t.taa_polish != Some(d.look.sky.taa_polish), "{q:?}");
            assert!(t.rcas != Some(d.look.sky.rcas), "{q:?}");
            assert!(t.auto_exposure_v2 != Some(d.look.sky.auto_exposure_v2), "{q:?}");
            assert!(t.dof != Some(d.look.sky.dof), "{q:?}");
            assert!(t.motion_blur != Some(d.look.sky.motion_blur), "{q:?}");
            assert!(t.bloom_karis != Some(d.look.sky.bloom_karis), "{q:?}");
            assert!(t.aniso_16x != Some(d.look.aniso_16x), "{q:?}");
            assert!(t.procedural_aa != Some(d.look.procedural_aa), "{q:?}");
        }
        let budgets: Vec<f64> = Quality::ALL.iter().map(|q| q.budget_ms()).collect();
        assert_eq!(budgets, vec![8.0, 10.0, 16.6, 33.3]);
    }

    #[test]
    fn hyper_contains_high() {
        let (h, y) = (Quality::High.tier(), Quality::Hyper.tier());
        let (h, y) = (h.lighting, y.lighting);
        assert!(!h.cascade_blend || y.cascade_blend);
        assert!(!h.light_shadow_moving || y.light_shadow_moving);
        assert!(!h.smooth_time || y.smooth_time);
        assert!(!h.ground_bounce || y.ground_bounce);
        for (name, a, b) in [
            ("far_shadows", h.far_shadows, y.far_shadows),
            ("ambient_volume", h.ambient_volume, y.ambient_volume),
            ("probe_grid", h.probe_grid, y.probe_grid),
            ("light_shadows", h.light_shadows, y.light_shadows),
            ("headlight_shadows", h.headlight_shadows, y.headlight_shadows),
            ("lit_fog", h.lit_fog, y.lit_fog),
        ] {
            assert!(b >= a, "{name}: hyper {b} below high {a}");
        }
        assert_eq!(h.mask() & y.mask(), h.mask(), "every feature on at high is on at hyper");
        assert!(Quality::Hyper.tier().shadow_map.unwrap_or(0) >= parse(&[]).look.shadow_map);
    }

    #[test]
    fn an_explicit_switch_wins_over_the_tier_wherever_it_stands() {
        for line in [&["--far-shadows", "2", "--quality", "high"][..], &["--quality", "high", "--far-shadows", "2"]] {
            assert_eq!(parse(line).look.lighting.far_shadows, 2, "{line:?}");
        }
        for line in [&["--no-cascade-blend", "--quality", "hyper"][..], &["--quality", "hyper", "--no-cascade-blend"]] {
            let a = parse(line);
            assert!(!a.look.lighting.cascade_blend, "{line:?}");
            assert_eq!(a.look.lighting.lit_fog, 2, "{line:?}: the rest of the tier stays");
        }
        for line in [&["--shadow-map", "3072", "--quality", "low"][..], &["--quality", "low", "--shadow-map", "3072"]] {
            let a = parse(line);
            assert_eq!(a.look.shadow_map, 3072, "{line:?}");
            assert!(!a.look.sky.ssr, "{line:?}: the rest of the tier stays");
        }
        assert_eq!(parse(&["--sky-quality", "medium", "--quality", "hyper"]).look.sky.quality, 1);
        assert_eq!(parse(&["--quality", "high", "--no-light-shadows", "--headlight-shadows", "4"]).look.lighting.light_shadows, 0);
        assert_eq!(parse(&["--quality", "high", "--headlight-shadows", "4"]).look.lighting.headlight_shadows, 4);
        // the last of two `--quality` wins; a feature alone needs no tier.
        assert_eq!(parse(&["--quality", "hyper", "--quality", "low"]).quality, Quality::Low);
        let alone = parse(&["--lit-fog", "2"]);
        assert_eq!((alone.quality, alone.look.lighting), (Quality::Medium, LightingOptions { lit_fog: 2, ..LightingOptions::OFF }));
    }

    #[test]
    fn optional_levels_take_a_number_only() {
        let high = Quality::High.tier().lighting;
        // no value: the high level, and the next switch is parsed as a switch.
        let a = parse(&["--far-shadows", "--bench", "--probe-grid"]);
        assert!(a.bench);
        assert_eq!((a.look.lighting.far_shadows, a.look.lighting.probe_grid), (high.far_shadows, PROBE_GRID_BARE));
        assert_eq!(parse(&["--probe-grid"]).look.lighting.probe_grid, 1, "bare --probe-grid draws the grid though high leaves it off");
        assert_eq!(parse(&["--light-shadows"]).look.lighting.light_shadows, high.light_shadows);
        assert_eq!(parse(&["--headlight-shadows"]).look.lighting.headlight_shadows, high.headlight_shadows);
        assert_eq!(parse(&["--ambient-volume", "2"]).look.lighting.ambient_volume, 2);
        assert_eq!(parse(&["--lit-fog", "0"]).look.lighting.lit_fog, 0);
        // lamps round up to sixteens, at most 48.
        for (lamps, steps) in [("1", 1), ("16", 1), ("17", 2), ("32", 2), ("48", 3), ("100", 3), ("0", 0)] {
            let a = parse(&["--light-shadows", lamps]);
            assert_eq!(a.look.lighting.light_shadows, steps, "--light-shadows {lamps}");
            assert_eq!(a.look.lighting.shadowed_lamps(), steps as u32 * 16);
        }
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--far-shadows", "3"]).is_err(), "a level past 2 is refused");
        assert!(raw(&["--quality", "ultra"]).is_err());
        assert!(raw(&["--quality"]).is_err());
        assert!(raw(&["--headlight-shadows", "300"]).is_err());
    }

    #[test]
    fn the_ground_bounce_comes_with_the_ambient_volume() {
        let lit = |line: &[&str]| parse(line).look.lighting;
        // on with the volume, wherever it comes from; off with `--no-ground-bounce` wherever it stands.
        for line in [&["--ambient-volume"][..], &["--ambient-volume", "2"], &["--quality", "high"], &["--quality", "hyper"], &["--ground-bounce", "--ambient-volume", "1"]] {
            let l = lit(line);
            assert!(l.ground_bounce && l.ground_bounce_on(), "{line:?}");
        }
        for (line, without) in [
            (&["--ambient-volume", "--no-ground-bounce"][..], &["--ambient-volume"][..]),
            (&["--no-ground-bounce", "--quality", "high"], &["--quality", "high"]),
            (&["--quality", "hyper", "--no-ground-bounce"], &["--quality", "hyper"]),
        ] {
            let l = lit(line);
            assert!(!l.ground_bounce && l.ambient_volume > 0, "{line:?}");
            assert_eq!(l, LightingOptions { ground_bounce: false, ..lit(without) }, "{line:?}: the rest stays");
        }
        // never without the volume: alone it is nothing, so the default frame is untouched.
        for line in [&["--ground-bounce"][..], &["--no-ground-bounce"], &["--quality", "high", "--no-ambient-volume"], &["--ground-bounce", "--ambient-volume", "0"]] {
            assert!(!lit(line).ground_bounce, "{line:?}");
        }
        assert_eq!(lit(&["--ground-bounce"]), LightingOptions::OFF);
        assert!(same(&parse(&["--no-ground-bounce", "--bench"]), &parse(&["--bench"])));
        // it has no bit of its own (the shader reads its row): the volume's bit is the mask.
        assert_eq!(lit(&["--ambient-volume"]).mask(), lit(&["--ambient-volume", "--no-ground-bounce"]).mask());
    }

    #[test]
    fn the_shadow_slope_bias_comes_with_high_and_hyper_and_its_switch_wins() {
        assert!(!parse(&[]).look.shadow_slope_bias, "off by default");
        for (line, want) in [
            (&["--quality", "low"][..], false),
            (&["--quality", "medium"], false),
            (&["--quality", "high"], true),
            (&["--quality", "hyper"], true),
            (&["--shadow-slope-bias"], true),
            (&["--quality", "high", "--no-shadow-slope-bias"], false),
            (&["--no-shadow-slope-bias", "--quality", "hyper"], false), // wherever it stands
            (&["--shadow-slope-bias", "--quality", "low"], true),
        ] {
            assert_eq!(parse(line).look.shadow_slope_bias, want, "{line:?}");
        }
        // it is a shadow setting, not a lighting addition: no lighting bit, and nothing else moves.
        let mut a = parse(&["--bench", "--shadow-slope-bias"]);
        assert_eq!(a.look.lighting, LightingOptions::OFF);
        a.look.shadow_slope_bias = false;
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-shadow-slope-bias", "--bench"]), &parse(&["--bench"])));
    }

    #[test]
    fn grime_comes_with_medium_high_and_hyper_and_its_switch_wins() {
        assert_eq!(parse(&[]).look.grime, 1, "on by default (medium, the street look)");
        for (line, want) in [
            (&["--quality", "low"][..], 0),
            (&["--quality", "medium"], 1),
            (&["--no-grime"], 0),
            (&["--quality", "high"], 1),
            (&["--quality", "hyper"], 2),
            (&["--grime"], 1),
            (&["--grime", "2"], 2),
            (&["--grime", "0"], 0),
            (&["--quality", "hyper", "--grime", "1"], 1),
            (&["--grime", "1", "--quality", "hyper"], 1), // wherever it stands
            (&["--quality", "high", "--no-grime"], 0),
            (&["--no-grime", "--quality", "hyper"], 0),
            (&["--grime", "--bench"], 1), // no value: the high level, the next switch parsed as a switch
        ] {
            assert_eq!(parse(line).look.grime, want, "{line:?}");
        }
        assert!(parse(&["--grime", "--bench"]).bench);
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--grime", "3"]).is_err(), "a level past 2 is refused");
        // a surface setting, not a lighting addition: nothing else moves, and `--no-grime` is the default less the grime.
        let mut a = parse(&["--bench", "--grime", "2"]);
        assert_eq!(a.look.lighting, LightingOptions::OFF);
        a.look.grime = 1;
        assert!(same(&a, &parse(&["--bench"])));
        let mut n = parse(&["--no-grime", "--bench"]);
        n.look.grime = 1;
        assert!(same(&n, &parse(&["--bench"])));
        // the frame switches carry it in their own bits: none at 0.
        assert_eq!(eo_render::facade::grime_bits(0), 0);
        assert_eq!(eo_render::facade::grime_bits(1) & !eo_render::facade::RUN_GRIME_MASK, 0);
        assert_eq!(eo_render::facade::grime_bits(2) >> eo_render::facade::RUN_GRIME_SHIFT, 2);
        assert_eq!(eo_render::facade::grime_bits(1) & eo_render::look::LookOptions::default().facade, 0, "no default switch shares its bits");
    }

    #[test]
    fn street_life_comes_with_high_and_hyper_and_its_switch_wins() {
        assert_eq!(parse(&[]).look.street_life, 0, "off by default");
        for (line, want) in [
            (&["--quality", "low"][..], 0),
            (&["--quality", "medium"], 0),
            (&["--quality", "high"], 1),
            (&["--quality", "hyper"], 2),
            (&["--street-life"], 1),
            (&["--street-life", "2"], 2),
            (&["--street-life", "0"], 0),
            (&["--quality", "hyper", "--street-life", "1"], 1),
            (&["--street-life", "1", "--quality", "hyper"], 1), // wherever it stands
            (&["--quality", "high", "--no-street-life"], 0),
            (&["--no-street-life", "--quality", "hyper"], 0),
            (&["--street-life", "--bench"], 1), // no value: the high level, the next switch parsed as a switch
        ] {
            assert_eq!(parse(line).look.street_life, want, "{line:?}");
        }
        assert!(parse(&["--street-life", "--bench"]).bench);
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--street-life", "3"]).is_err(), "a level past 2 is refused");
        // a surface setting of its own: nothing else moves (not the grime), and `--no-street-life` alone is no flag.
        let mut a = parse(&["--bench", "--street-life", "2"]);
        assert_eq!((a.look.lighting, a.look.grime), (LightingOptions::OFF, 1));
        a.look.street_life = 0;
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-street-life", "--bench"]), &parse(&["--bench"])));
        // the frame switches carry it in their own bits: none at 0, none shared with the grime or a default switch.
        use eo_render::facade::{RUN_GRIME_MASK, RUN_STREET_LIFE_MASK, RUN_STREET_LIFE_SHIFT, street_life_bits};
        assert_eq!(street_life_bits(0), 0);
        assert_eq!(street_life_bits(2) >> RUN_STREET_LIFE_SHIFT, 2);
        assert_eq!(street_life_bits(1) & !RUN_STREET_LIFE_MASK, 0);
        assert_eq!(RUN_STREET_LIFE_MASK & RUN_GRIME_MASK, 0);
        assert_eq!(RUN_STREET_LIFE_MASK & eo_render::look::LookOptions::default().facade, 0);
    }

    #[test]
    fn stand_ins_come_with_medium_high_and_hyper_and_their_switch_wins() {
        assert!(parse(&[]).props2.stand_ins, "on by default (medium, the street look)");
        for (line, want) in [
            (&["--quality", "low"][..], false),
            (&["--quality", "medium"], true),
            (&["--no-stand-ins"], false),
            (&["--quality", "high"], true),
            (&["--quality", "hyper"], true),
            (&["--stand-ins"], true),
            (&["--quality", "high", "--no-stand-ins"], false),
            (&["--no-stand-ins", "--quality", "hyper"], false), // wherever it stands
            (&["--stand-ins", "--quality", "low"], true),
            (&["--stand-ins", "--no-props2"], true), // the props2 switches leave it
        ] {
            assert_eq!(parse(line).props2.stand_ins, want, "{line:?}");
        }
        let mut n = parse(&["--no-stand-ins", "--bench"]);
        n.props2.stand_ins = true;
        assert!(same(&n, &parse(&["--bench"])), "--no-stand-ins moves nothing else");
    }

    #[test]
    fn tree_basins_come_with_every_tier_and_their_switch_wins() {
        assert!(parse(&[]).props2.tree_basins, "on by default");
        for (line, want) in [
            (&["--quality", "low"][..], true),
            (&["--quality", "hyper"], true),
            (&["--no-tree-basins"], false),
            (&["--no-tree-basins", "--quality", "high"], false), // wherever it stands
            (&["--no-tree-basins", "--tree-basins"], true),
            (&["--no-tree-basins", "--no-props2"], false),
        ] {
            assert_eq!(parse(line).props2.tree_basins, want, "{line:?}");
        }
        let mut n = parse(&["--no-tree-basins", "--bench"]);
        n.props2.tree_basins = true;
        assert!(same(&n, &parse(&["--bench"])), "--no-tree-basins moves nothing else");
        assert_eq!(tree_basins_json(&parse(&[]))["on"].as_bool(), Some(true));
    }

    #[test]
    fn surveyed_furniture_comes_with_every_tier_and_its_switch_wins() {
        assert!(parse(&[]).props2.surveyed_furniture, "on by default");
        for (line, want) in [
            (&["--quality", "low"][..], true),
            (&["--quality", "medium"], true),
            (&["--quality", "high"], true),
            (&["--quality", "hyper"], true),
            (&["--no-surveyed-furniture"], false),
            (&["--quality", "hyper", "--no-surveyed-furniture"], false),
            (&["--no-surveyed-furniture", "--quality", "high"], false), // wherever it stands
            (&["--no-surveyed-furniture", "--surveyed-furniture"], true), // the last wins
            (&["--no-surveyed-furniture", "--no-props2"], false), // the props2 switches leave it
        ] {
            assert_eq!(parse(line).props2.surveyed_furniture, want, "{line:?}");
        }
        let mut n = parse(&["--no-surveyed-furniture", "--bench"]);
        n.props2.surveyed_furniture = true;
        assert!(same(&n, &parse(&["--bench"])), "--no-surveyed-furniture moves nothing else");
        let j = surveyed_furniture_json(&parse(&[]));
        assert_eq!(j["on"].as_bool(), Some(true));
        assert!(j["rare_kinds"].as_array().unwrap().iter().any(|k| k == "bollard"));
    }

    #[test]
    fn the_cinematic_look_comes_with_high_and_hyper_and_its_switch_wins() {
        let d = parse(&[]);
        assert_eq!((d.look.look, d.look.sky.cinematic), (LookProfile::Default, false), "off by default");
        for (line, want) in [
            (&["--quality", "low"][..], LookProfile::Default),
            (&["--quality", "medium"], LookProfile::Default),
            (&["--quality", "high"], LookProfile::Cinematic),
            (&["--quality", "hyper"], LookProfile::Cinematic),
            (&["--look", "cinematic"], LookProfile::Cinematic),
            (&["--look", "default"], LookProfile::Default),
            (&["--quality", "high", "--no-look"], LookProfile::Default),
            (&["--no-look", "--quality", "hyper"], LookProfile::Default), // wherever it stands
            (&["--quality", "hyper", "--look", "default"], LookProfile::Default),
            (&["--quality", "low", "--look", "cinematic"], LookProfile::Cinematic),
            (&["--look", "cinematic", "--no-sky"], LookProfile::Cinematic),
        ] {
            let a = parse(line);
            assert_eq!(a.look.look, want, "{line:?}");
            assert_eq!(a.look.sky.cinematic, want.is_cinematic(), "{line:?}: the sky's copy follows");
        }
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--look", "filmic"]).is_err(), "an unknown profile is refused");
        assert!(raw(&["--look"]).is_err(), "--look needs a value");
        // no tier entry equals the default, and the profile moves nothing else.
        for q in Quality::ALL {
            assert!(q.tier().look != Some(d.look.look), "{q:?}");
        }
        let mut a = parse(&["--bench", "--look", "cinematic"]);
        (a.look.look, a.look.sky.cinematic) = (LookProfile::Default, false);
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-look", "--bench"]), &parse(&["--bench"])), "--no-look alone is no flag");
        assert!(same(&parse(&["--look", "default", "--bench"]), &parse(&["--bench"])));
        let j = look_profile_json(&parse(&["--quality", "hyper"]));
        assert_eq!((j["on"].as_bool(), j["profile"].as_str()), (Some(true), Some("cinematic")));
        assert_eq!(look_profile_json(&d)["on"].as_bool(), Some(false));
    }

    #[test]
    fn the_photo_finish_comes_with_high_and_hyper_and_its_switch_wins() {
        assert_eq!(parse(&[]).look.photo_finish, 0, "off by default");
        for (line, want) in [
            (&["--quality", "low"][..], 0),
            (&["--quality", "medium"], 0),
            (&["--quality", "high"], 1),
            (&["--quality", "hyper"], 2),
            (&["--photo-finish"], 1),
            (&["--photo-finish", "2"], 2),
            (&["--photo-finish", "0"], 0),
            (&["--quality", "hyper", "--photo-finish", "1"], 1),
            (&["--photo-finish", "1", "--quality", "hyper"], 1), // wherever it stands
            (&["--quality", "high", "--no-photo-finish"], 0),
            (&["--no-photo-finish", "--quality", "hyper"], 0),
            (&["--photo-finish", "--bench"], 1), // no value: the high level, the next switch parsed as a switch
        ] {
            assert_eq!(parse(line).look.photo_finish, want, "{line:?}");
        }
        assert!(parse(&["--photo-finish", "--bench"]).bench);
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--photo-finish", "3"]).is_err(), "a level past 2 is refused");
        // a finish of its own: nothing else moves, and `--no-photo-finish` alone is no flag.
        let mut a = parse(&["--bench", "--photo-finish", "2"]);
        assert_eq!((a.look.lighting, a.look.grime, a.look.street_life), (LightingOptions::OFF, 1, 0));
        a.look.photo_finish = 0;
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-photo-finish", "--bench"]), &parse(&["--bench"])));
        // the bench JSON's record.
        let j = photo_finish_json(&parse(&["--photo-finish", "2"]));
        assert_eq!((j["on"].as_bool(), j["level"].as_u64()), (Some(true), Some(2)));
        assert_eq!(photo_finish_json(&parse(&[]))["on"].as_bool(), Some(false));
    }

    #[test]
    fn facade_clutter_comes_with_high_and_hyper_and_its_switch_wins() {
        assert_eq!(parse(&[]).facade_clutter, 0, "off by default");
        for (line, want) in [
            (&["--quality", "low"][..], 0),
            (&["--quality", "medium"], 0),
            (&["--quality", "high"], 1),
            (&["--quality", "hyper"], 2),
            (&["--facade-clutter"], 1),
            (&["--facade-clutter", "2"], 2),
            (&["--facade-clutter", "0"], 0),
            (&["--quality", "hyper", "--facade-clutter", "1"], 1),
            (&["--facade-clutter", "1", "--quality", "hyper"], 1), // wherever it stands
            (&["--quality", "high", "--no-facade-clutter"], 0),
            (&["--no-facade-clutter", "--quality", "hyper"], 0),
            (&["--facade-clutter", "--bench"], 1), // no value: the high level, the next switch parsed as a switch
        ] {
            assert_eq!(parse(line).facade_clutter, want, "{line:?}");
        }
        assert!(parse(&["--facade-clutter", "--bench"]).bench);
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--facade-clutter", "3"]).is_err(), "a level past 2 is refused");
        // a world detail of its own: nothing else moves, and `--no-facade-clutter` alone is no flag.
        let mut a = parse(&["--bench", "--facade-clutter", "2"]);
        assert_eq!((a.look.lighting, a.look.grime, a.look.street_life), (LightingOptions::OFF, 1, 0));
        a.facade_clutter = 0;
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-facade-clutter", "--bench"]), &parse(&["--bench"])));
        let j = facade_clutter_json(&parse(&["--facade-clutter", "2"]));
        assert_eq!((j["on"].as_bool(), j["level"].as_u64()), (Some(true), Some(2)));
        assert_eq!(facade_clutter_json(&parse(&[]))["on"].as_bool(), Some(false));
    }

    #[test]
    fn kit_detail_comes_with_high_and_hyper_and_its_switch_wins() {
        assert!(!parse(&[]).kit_detail, "off on default medium tier");
        for (line, want) in [
            (&["--quality", "low"][..], false),
            (&["--quality", "medium"], false),
            (&["--quality", "high"], true),
            (&["--quality", "hyper"], true),
            (&["--kit-detail"], true),
            (&["--no-kit-detail"], false),
            (&["--quality", "medium", "--kit-detail"], true),
            (&["--kit-detail", "--quality", "low"], true),
            (&["--quality", "high", "--no-kit-detail"], false),
            (&["--no-kit-detail", "--quality", "hyper"], false),
            (&["--kit-detail", "--no-kit-detail"], false),
            (&["--no-kit-detail", "--kit-detail"], true),
        ] {
            assert_eq!(parse(line).kit_detail, want, "{line:?}");
        }
        let mut a = parse(&["--bench", "--kit-detail"]);
        a.kit_detail = false;
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-kit-detail", "--bench"]), &parse(&["--bench"])));
    }

    #[test]
    fn urban_curb_edges_comes_with_high_and_hyper_and_its_switch_wins() {
        assert!(!parse(&[]).urban_curb_edges, "off on default medium tier");
        for (line, want) in [
            (&["--quality", "low"][..], false),
            (&["--quality", "medium"], false),
            (&["--quality", "high"], true),
            (&["--quality", "hyper"], true),
            (&["--play-look"], true),
            (&["--play-look", "--no-urban-curb-edges"], false),
            (&["--urban-curb-edges"], true),
            (&["--no-urban-curb-edges"], false),
            (&["--quality", "medium", "--urban-curb-edges"], true),
            (&["--urban-curb-edges", "--quality", "low"], true),
            (&["--quality", "high", "--no-urban-curb-edges"], false),
            (&["--no-urban-curb-edges", "--quality", "hyper"], false),
            (&["--urban-curb-edges", "--no-urban-curb-edges"], false),
            (&["--no-urban-curb-edges", "--urban-curb-edges"], true),
        ] {
            assert_eq!(parse(line).urban_curb_edges, want, "{line:?}");
        }
        let mut a = parse(&["--bench", "--urban-curb-edges"]);
        a.urban_curb_edges = false;
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-urban-curb-edges", "--bench"]), &parse(&["--bench"])));
    }

    #[test]
    fn car_detail_comes_with_high_and_hyper_and_its_switch_wins() {
        assert_eq!(parse(&[]).car_detail, 0, "off by default");
        for (line, want) in [
            (&["--quality", "low"][..], 0),
            (&["--quality", "medium"], 0),
            (&["--quality", "high"], 1),
            (&["--quality", "hyper"], 2),
            (&["--car-detail"], 1),
            (&["--car-detail", "2"], 2),
            (&["--car-detail", "0"], 0),
            (&["--quality", "hyper", "--car-detail", "1"], 1),
            (&["--car-detail", "1", "--quality", "hyper"], 1), // wherever it stands
            (&["--quality", "high", "--no-car-detail"], 0),
            (&["--no-car-detail", "--quality", "hyper"], 0),
            (&["--car-detail", "--bench"], 1), // no value: the high level, the next switch parsed as a switch
        ] {
            assert_eq!(parse(line).car_detail, want, "{line:?}");
        }
        assert!(parse(&["--car-detail", "--bench"]).bench);
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--car-detail", "3"]).is_err(), "a level past 2 is refused");
        // a detail of its own: nothing else moves, and `--no-car-detail` alone is no flag.
        let mut a = parse(&["--bench", "--car-detail", "2"]);
        assert_eq!((a.look.lighting, a.look.grime, a.facade_clutter), (LightingOptions::OFF, 1, 0));
        a.car_detail = 0;
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-car-detail", "--bench"]), &parse(&["--bench"])));
        // the bench JSON's record: level 0 keeps the browser build's tiers, each level widens them.
        let (off, one, two) = (car_detail_json(&parse(&[])), car_detail_json(&parse(&["--car-detail"])), car_detail_json(&parse(&["--car-detail", "2"])));
        assert_eq!((off["on"].as_bool(), off["far_body"].as_bool()), (Some(false), Some(false)));
        assert_eq!((two["on"].as_bool(), two["level"].as_u64()), (Some(true), Some(2)));
        let caps = |j: &serde_json::Value| j["vehicle_cap_lod0_lod1"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect::<Vec<_>>();
        let radii = |j: &serde_json::Value| j["vehicle_radius_m"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>();
        assert_eq!(caps(&off), vec![2, 10], "level 0: the JS overlay's caps");
        assert!(caps(&off).iter().zip(caps(&one)).all(|(a, b)| a < &b) && caps(&one).iter().zip(caps(&two)).all(|(a, b)| a < &b));
        assert!(radii(&off)[..3].iter().zip(&radii(&one)[..3]).all(|(a, b)| a < b) && radii(&one)[..3].iter().zip(&radii(&two)[..3]).all(|(a, b)| a < b));
        assert_eq!(radii(&off)[3], radii(&two)[3], "the far slot ends where it did");
    }

    #[test]
    fn structures_and_tunnels_are_world_switches() {
        use eo_structures::StructureOptions;
        // off by default and under every tier.
        assert_eq!(parse(&[]).structures, None);
        for q in ["low", "medium", "high", "hyper"] {
            assert_eq!(parse(&["--quality", q]).structures, None, "--quality {q}");
        }
        let on = |tunnels| Some(StructureOptions { tunnels });
        for (line, want) in [
            (&["--structures"][..], on(false)),
            (&["--structures", "--tunnels"], on(true)),
            (&["--tunnels", "--structures"], on(true)), // wherever it stands
            (&["--tunnels"], None),                     // tunnels only with structures
            (&["--structures", "--no-structures"], None),
            (&["--no-structures", "--structures"], on(false)), // the last one wins
            (&["--structures", "--tunnels", "--no-tunnels"], on(false)),
            (&["--quality", "hyper", "--structures", "--bench"], on(false)),
        ] {
            let a = parse(line);
            assert_eq!(a.structures, want, "{line:?}");
        }
        // nothing else moves: the same Args as without them, but for the field.
        let mut a = parse(&["--bench", "--structures", "--tunnels"]);
        a.structures = None;
        assert!(same(&a, &parse(&["--bench"])));
    }

    #[test]
    fn the_shop_light_comes_with_high_and_hyper_and_its_switch_wins() {
        assert_eq!(parse(&[]).look.sky.shop_light, 0, "off by default");
        for (line, want) in [
            (&["--quality", "low"][..], 0),
            (&["--quality", "medium"], 0),
            (&["--quality", "high"], 1),
            (&["--quality", "hyper"], 2),
            (&["--shop-light"], 1),
            (&["--shop-light", "2"], 2),
            (&["--shop-light", "0"], 0),
            (&["--quality", "hyper", "--shop-light", "1"], 1),
            (&["--shop-light", "1", "--quality", "hyper"], 1), // wherever it stands
            (&["--quality", "high", "--no-shop-light"], 0),
            (&["--no-shop-light", "--quality", "hyper"], 0),
            (&["--shop-light", "--bench"], 1), // no value: the high level, the next switch parsed as a switch
        ] {
            assert_eq!(parse(line).look.sky.shop_light, want, "{line:?}");
        }
        assert!(parse(&["--shop-light", "--bench"]).bench);
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--shop-light", "3"]).is_err(), "a level past 2 is refused");
        // a night setting of its own: nothing else moves, and `--no-shop-light` alone is no flag.
        let mut a = parse(&["--bench", "--shop-light", "2"]);
        assert_eq!((a.look.lighting, a.look.grime, a.look.street_life, a.look.photo_finish), (LightingOptions::OFF, 1, 0, 0));
        a.look.sky.shop_light = 0;
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-shop-light", "--bench"]), &parse(&["--bench"])));
        // the bench JSON's record.
        let j = shop_light_json(&parse(&["--shop-light", "2"]), None);
        assert_eq!((j["on"].as_bool(), j["level"].as_u64(), j["reach_m"].as_f64()), (Some(true), Some(2), Some(300.0)));
        assert_eq!(shop_light_json(&parse(&[]), None)["on"].as_bool(), Some(false));
    }

    #[test]
    fn the_sea_wind_texture_and_lean_come_with_high_and_hyper_and_their_switches_win() {
        use eo_render::water::FEAT_WIND;
        use eo_water::switches::LEAN;
        let parts = |a: &Args| (a.look.water_features & FEAT_WIND != 0, a.look.water_parts_off & LEAN == 0);
        let d = parse(&[]);
        assert_eq!(parts(&d), (false, false), "medium leaves both out");
        assert_eq!(d.look.water_features | FEAT_WIND, eo_render::water::FEAT_ALL, "and only the wind texture of the features");
        assert_eq!(d.look.water_parts_off, LEAN, "and only the lean of the parts");
        for (line, want) in [
            (&["--quality", "low"][..], (false, false)),
            (&["--quality", "medium"], (false, false)),
            (&["--quality", "high"], (true, true)),
            (&["--quality", "hyper"], (true, true)),
            (&["--water-wind-texture"], (true, false)),
            (&["--water-lean"], (false, true)),
            (&["--quality", "high", "--no-water-wind-texture"], (false, true)),
            (&["--no-water-lean", "--quality", "hyper"], (true, false)), // wherever it stands
            (&["--quality", "low", "--water-wind-texture", "--water-lean"], (true, true)),
            (&["--water-lean", "--no-water-lean"], (false, false)), // a `--no-` form wins wherever it stands
            (&["--no-water-wind-texture", "--water-wind-texture", "--quality", "hyper"], (false, true)),
        ] {
            assert_eq!(parts(&parse(line)), want, "{line:?}");
        }
        // the other features and switches are untouched by the tier.
        let a = parse(&["--quality", "high", "--no-water-glint"]);
        assert_eq!(a.look.water_features, eo_render::water::FEAT_ALL & !eo_render::water::FEAT_GLINT);
        let b = parse(&["--quality", "high", "--no-water-foam-lace"]);
        assert_eq!(b.look.water_features, eo_render::water::FEAT_ALL & !eo_render::water::FEAT_FOAM_LACE);
    }

    #[test]
    fn aaa_buildings_comes_with_high_and_hyper_and_its_switches_win() {
        use eo_render::look::{AAA_AERIAL, AAA_ALL, AAA_BOUNCE, AAA_BRDF, AAA_CLOUD_REFL, AAA_DETAIL, AAA_SKYLINE_FIELD};
        assert_eq!(parse(&[]).look.aaa_buildings, 0, "off by default (medium untouched)");
        assert!(!parse(&[]).look.sky.aaa_aerial);
        for (line, want) in [
            (&["--quality", "low"][..], 0),
            (&["--quality", "medium"], 0),
            (&["--quality", "high"], AAA_ALL),
            (&["--quality", "hyper"], AAA_ALL),
            (&["--aaa-buildings"], AAA_ALL),
            (&["--quality", "high", "--no-aaa-buildings"], 0),
            (&["--no-aaa-buildings", "--quality", "hyper"], 0),
            (&["--aaa-buildings", "--quality", "low"], AAA_ALL),
            (&["--quality", "high", "--no-skyline-aerial"], AAA_ALL & !AAA_AERIAL),
            (&["--no-building-clouds", "--quality", "high"], AAA_ALL & !AAA_CLOUD_REFL),
            (&["--skyline-brdf", "--skyline-bounce"], AAA_BRDF | eo_render::look::AAA_SHADE_FILL | eo_render::look::AAA_NIGHT_INDIGO | AAA_BOUNCE),
            (&["--aaa-buildings", "--no-skyline-detail"], AAA_ALL & !AAA_DETAIL),
            (&["--quality", "high", "--no-skyline-field"], AAA_ALL & !AAA_SKYLINE_FIELD),
            (&["--quality", "high", "--no-shade-fill"], AAA_ALL),
            (&["--quality", "high", "--shade-fill"], AAA_ALL | eo_render::look::AAA_SHADE_FILL),
            (&["--no-night-indigo", "--quality", "hyper"], AAA_ALL & !eo_render::look::AAA_NIGHT_INDIGO),
            (&["--quality", "high", "--no-leaf-tint", "--no-leaf-sky-wrap"], AAA_ALL & !(eo_render::look::AAA_LEAF_TINT | eo_render::look::AAA_LEAF_SKY_WRAP)),
            (&["--skyline-detail"], AAA_DETAIL | eo_render::look::AAA_LEAF_TINT | eo_render::look::AAA_LEAF_SKY_WRAP),
            (&["--quality", "high", "--leaf-palette"], AAA_ALL | eo_render::look::AAA_LEAF_PALETTE),
            (&["--quality", "high", "--leaf-palette", "--no-leaf-palette"], AAA_ALL),
            (&["--skyline-brdf", "--no-shade-fill"], AAA_BRDF | eo_render::look::AAA_NIGHT_INDIGO),
        ] {
            let a = parse(line);
            assert_eq!(a.look.aaa_buildings, want, "{line:?}");
            assert_eq!(a.look.sky.aaa_aerial, (want & AAA_AERIAL) != 0, "{line:?}");
        }
        let mut a = parse(&["--bench", "--aaa-buildings"]);
        a.look.aaa_buildings = 0;
        a.look.sky.aaa_aerial = false;
        assert!(same(&a, &parse(&["--bench"])));
        assert!(same(&parse(&["--no-aaa-buildings", "--bench"]), &parse(&["--bench"])));
    }

    #[test]
    fn pillar_4c_volumetrics_switches_parity_and_weather_marine() {
        // Default `medium` and `low` leave `--god-rays` and `--marine-fog` OFF so `medium` stays bit-identical.
        let med = parse(&[]);
        assert!(!med.look.sky.god_rays && !med.look.sky.marine_fog);
        assert!(med.look.sky.fog && med.look.sky.shafts);
        let low = parse(&["--quality", "low"]);
        assert!(!low.look.sky.god_rays && !low.look.sky.marine_fog && low.look.sky.fog && !low.look.sky.shafts);

        // `high`, `hyper`, and `--play-look` enable `--god-rays` and `--marine-fog`.
        for line in [&["--quality", "high"][..], &["--quality", "hyper"], &["--play-look"]] {
            let a = parse(line);
            assert!(a.look.sky.god_rays && a.look.sky.marine_fog, "{line:?}");
            assert!(a.look.sky.fog && a.look.sky.shafts, "{line:?}");
            assert_eq!(lighting_json(&a)["god_rays"], true);
            assert_eq!(lighting_json(&a)["marine_fog"], true);
        }

        // Kill switches and positive overrides win wherever they stand on the command line.
        for line in [&["--no-god-rays", "--quality", "high"][..], &["--quality", "hyper", "--no-god-rays"]] {
            let a = parse(line);
            assert!(!a.look.sky.god_rays && a.look.sky.marine_fog, "{line:?}");
            assert_eq!(lighting_json(&a)["god_rays"], false);
        }
        for line in [&["--no-marine-fog", "--quality", "high"][..], &["--quality", "hyper", "--no-marine-fog"]] {
            let a = parse(line);
            assert!(!a.look.sky.marine_fog && a.look.sky.god_rays, "{line:?}");
            assert_eq!(lighting_json(&a)["marine_fog"], false);
        }
        assert!(parse(&["--quality", "low", "--shafts"]).look.sky.shafts);
        assert!(parse(&["--shafts", "--quality", "low"]).look.sky.shafts);
        assert!(!parse(&["--quality", "high", "--no-shafts"]).look.sky.shafts);
        assert!(!parse(&["--fog", "--no-fog"]).look.sky.fog);
        assert!(parse(&["--no-fog", "--fog"]).look.sky.fog);
        assert!(!parse(&["--shafts", "--no-shafts"]).look.sky.shafts);
        assert!(parse(&["--no-shafts", "--shafts"]).look.sky.shafts);
        assert!(!parse(&["--quality", "high", "--no-sky"]).look.sky.god_rays);
        assert!(!parse(&["--quality", "high", "--no-sky"]).look.sky.marine_fog);

        // Opting in on `medium` moves only the toggled field.
        let mut gr = parse(&["--bench", "--god-rays"]);
        assert!(gr.look.sky.god_rays);
        gr.look.sky.god_rays = false;
        assert!(same(&gr, &parse(&["--bench"])));
        let mut mf = parse(&["--bench", "--marine-fog"]);
        assert!(mf.look.sky.marine_fog);
        mf.look.sky.marine_fog = false;
        assert!(same(&mf, &parse(&["--bench"])));

        // `--weather marine` and `--weather marine-layer` select `eo_sky::Kind::Marine`.
        for w in ["marine", "marine-layer"] {
            assert_eq!(parse(&["--weather", w]).look.sky.weather, eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Marine));
        }

        // `--connect` accepts all 8 volumetric switches symmetrically.
        assert!(crate::net::parse_connect_for_test(&[
            "--connect", "local", "--fog", "--no-fog", "--shafts", "--no-shafts",
            "--god-rays", "--no-god-rays", "--marine-fog", "--no-marine-fog",
        ].map(String::from)).is_ok());
    }

    #[test]
    fn pillar_5_camera_post_switches_and_tiers() {
        // Default `medium` and `low` leave all Pillar 5 post features (incl. TSR & DRS) OFF and render_scale == 1.0 so `medium` stays 100% bit-identical.
        let med = parse(&[]);
        assert!(med.look.sky.taa && med.look.sky.bloom);
        assert!(!med.look.sky.tsr && med.look.sky.drs_target_fps == 0.0 && (med.look.sky.drs_min_scale - 0.50).abs() < 1e-6);
        assert!(!med.look.sky.taa_polish && !med.look.sky.rcas && !med.look.sky.auto_exposure_v2);
        assert!(!med.look.sky.dof && !med.look.sky.motion_blur && !med.look.sky.bloom_karis);
        assert!((med.look.sky.render_scale - 1.0).abs() < 1e-6);

        let low = parse(&["--quality", "low"]);
        assert!(low.look.sky.taa && !low.look.sky.bloom);
        assert!(low.look.sky.tsr && low.look.sky.rcas && low.look.sky.motion_vectors);
        assert!(low.look.aniso_16x && low.look.procedural_aa && low.look.sky.drs_target_fps == 0.0);
        assert!(!low.look.sky.taa_polish && !low.look.sky.auto_exposure_v2);
        assert!(!low.look.sky.dof && !low.look.sky.motion_blur && !low.look.sky.bloom_karis);
        assert!((low.look.sky.render_scale - 1.0).abs() < 1e-6);
        let med = parse(&["--quality", "medium"]);
        assert!(!med.look.sky.motion_vectors && !med.look.sky.tsr && med.look.sky.drs_target_fps == 0.0);
        assert_eq!(lighting_json(&med)["motion_vectors"], false);
        assert_eq!(lighting_json(&med)["tsr"], false);
        assert_eq!(lighting_json(&med)["drs_target_fps"], 0.0);
        // `--bloom` overrides `low`'s default off wherever it stands.
        assert!(parse(&["--quality", "low", "--bloom"]).look.sky.bloom);
        assert!(parse(&["--bloom", "--quality", "low"]).look.sky.bloom);

        // `high`, `hyper`, and `--play-look` enable TSR + Pillar 5 polish at native 1.0 while keeping DRS strictly OFF by default (Rule R36).
        for line in [&["--quality", "high"][..], &["--quality", "hyper"], &["--play-look"]] {
            let a = parse(line);
            assert!(a.look.sky.taa && a.look.sky.tsr && a.look.sky.bloom, "{line:?}");
            assert_eq!(a.look.sky.drs_target_fps, 0.0, "DRS must stay OFF by default for {line:?}");
            assert!(a.look.sky.taa_polish && a.look.sky.rcas && a.look.sky.auto_exposure_v2, "{line:?}");
            assert!(a.look.sky.motion_blur && a.look.sky.bloom_karis && a.look.sky.motion_vectors, "{line:?}");
            // Play stays sharp until focus is asked for (`--dof`; play_look_tests.rs).
            let focus = line[0] != "--play-look";
            assert_eq!(a.look.sky.dof, focus, "{line:?}");
            assert!((a.look.sky.render_scale - 1.0).abs() < 1e-6, "{line:?}");
            let j = lighting_json(&a);
            assert_eq!(j["tsr"], true);
            assert_eq!(j["drs_target_fps"], 0.0);
            assert_eq!(j["drs_min_scale"], 0.5);
            assert_eq!(j["taa_polish"], true);
            assert_eq!(j["rcas"], true);
            assert_eq!(j["auto_exposure_v2"], true);
            assert_eq!(j["dof"], focus);
            assert_eq!(j["motion_blur"], true);
            assert_eq!(j["bloom_karis"], true);
            assert_eq!(j["motion_vectors"], true);
        }

        // Kill switches win over `high` / `hyper` wherever they stand on the command line.
        let killed = parse(&[
            "--no-taa", "--no-tsr", "--no-taa-polish", "--no-rcas", "--no-auto-exposure-v2",
            "--no-dof", "--no-motion-blur", "--no-bloom", "--no-bloom-karis",
            "--no-motion-vectors", "--quality", "hyper",
        ]);
        assert!(!killed.look.sky.taa && !killed.look.sky.tsr && !killed.look.sky.taa_polish && !killed.look.sky.rcas);
        assert!(!killed.look.sky.auto_exposure_v2 && !killed.look.sky.dof && !killed.look.sky.motion_blur);
        assert!(!killed.look.sky.bloom && !killed.look.sky.bloom_karis && !killed.look.sky.motion_vectors);
        assert!(!parse(&["--play-look", "--no-tsr"]).look.sky.tsr);
        assert!(!parse(&["--play-look", "--no-motion-vectors"]).look.sky.motion_vectors);

        // `--dynamic-res [fps]` / `--no-dynamic-res` / `--drs-min <0.5..=1.0>`.
        assert!((parse(&["--dynamic-res"]).look.sky.drs_target_fps - 60.0).abs() < 1e-6);
        assert!((parse(&["--dynamic-res", "90"]).look.sky.drs_target_fps - 90.0).abs() < 1e-6);
        assert!((parse(&["--dynamic-res", "--bench"]).look.sky.drs_target_fps - 60.0).abs() < 1e-6);
        assert!(parse(&["--dynamic-res", "--bench"]).bench);
        assert_eq!(parse(&["--dynamic-res", "90", "--no-dynamic-res"]).look.sky.drs_target_fps, 0.0);
        assert!((parse(&["--dynamic-res", "120", "--drs-min", "0.65"]).look.sky.drs_min_scale - 0.65).abs() < 1e-6);

        // `--render-scale <0.5..=2.0>`, `--taau [0.5..=1.0]`, `--no-taau`, `--ssaa [1.0..=2.0]`, and `--no-ssaa`.
        assert!((parse(&["--render-scale", "0.75"]).look.sky.render_scale - 0.75).abs() < 1e-6);
        assert!((parse(&["--render-scale", "1.05"]).look.sky.render_scale - 1.05).abs() < 1e-6);
        assert!((parse(&["--render-scale", "2.0"]).look.sky.render_scale - 2.0).abs() < 1e-6);
        assert!((parse(&["--ssaa"]).look.sky.render_scale - 1.5).abs() < 1e-6);
        assert!((parse(&["--ssaa", "1.75"]).look.sky.render_scale - 1.75).abs() < 1e-6);
        assert!((parse(&["--ssaa", "--bench"]).look.sky.render_scale - 1.5).abs() < 1e-6);
        assert!(parse(&["--ssaa", "--bench"]).bench);
        assert!((parse(&["--ssaa", "1.75", "--no-ssaa"]).look.sky.render_scale - 1.0).abs() < 1e-6);
        assert!((parse(&["--taau"]).look.sky.render_scale - 0.75).abs() < 1e-6);
        assert!((parse(&["--taau", "0.65"]).look.sky.render_scale - 0.65).abs() < 1e-6);
        assert!((parse(&["--taau", "--bench"]).look.sky.render_scale - 0.75).abs() < 1e-6);
        assert!(parse(&["--taau", "--bench"]).bench);
        assert!((parse(&["--render-scale", "0.75", "--no-taau"]).look.sky.render_scale - 1.0).abs() < 1e-6);
        let raw = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(raw(&["--render-scale"]).is_err());
        assert!(raw(&["--render-scale", "0.49"]).is_err());
        assert!(raw(&["--render-scale", "2.05"]).is_err());
        assert!(raw(&["--ssaa", "0.9"]).is_err());
        assert!(raw(&["--ssaa", "2.1"]).is_err());
        assert!(raw(&["--taau", "0.4"]).is_err());
        assert!(raw(&["--taau", "1.1"]).is_err());
        assert!(raw(&["--dynamic-res", "10"]).is_err());
        assert!(raw(&["--dynamic-res", "300"]).is_err());
        assert!(raw(&["--drs-min"]).is_err());
        assert!(raw(&["--drs-min", "0.49"]).is_err());
        assert!(raw(&["--drs-min", "1.01"]).is_err());
        assert!(raw(&["--drs-min", "1.1"]).is_err());

        // Opting into each Pillar 5 feature on `medium` moves only its own field.
        let mut s = parse(&["--bench", "--dof"]);
        assert!(s.look.sky.dof);
        s.look.sky.dof = false;
        assert!(same(&s, &parse(&["--bench"])));

        // `--no-sky` suppresses tier Pillar 5 sky options.
        let ns = parse(&["--quality", "high", "--no-sky"]);
        assert!(!ns.look.sky.taa && !ns.look.sky.tsr && !ns.look.sky.taa_polish && !ns.look.sky.dof && !ns.look.sky.motion_blur && !ns.look.sky.bloom && !ns.look.sky.motion_vectors);
        assert_eq!(ns.look.sky.drs_target_fps, 0.0);

        // `--connect` accepts all Pillar 5 + AA2 switches symmetrically.
        assert!(crate::net::parse_connect_for_test(&[
            "--connect", "local", "--taa", "--no-taa", "--tsr", "--no-tsr",
            "--cmaa2", "--no-cmaa2", "--metalfx", "--no-metalfx", "--aniso-16x", "--no-aniso-16x",
            "--procedural-aa", "--no-procedural-aa",
            "--z-stabilize", "--no-z-stabilize",
            "--taa-polish", "--no-taa-polish",
            "--render-scale", "1.5", "--taau", "--no-taau", "--ssaa", "1.5", "--no-ssaa",
            "--dynamic-res", "90", "--no-dynamic-res", "--drs-min", "0.60",
            "--rcas", "--no-rcas",
            "--auto-exposure-v2", "--no-auto-exposure-v2", "--dof", "--no-dof",
            "--motion-blur", "--no-motion-blur", "--bloom", "--no-bloom",
            "--bloom-karis", "--no-bloom-karis", "--motion-vectors", "--no-motion-vectors",
        ].map(String::from)).is_ok());
    }

    #[test]
    fn aa2_aniso16x_cmaa2_ssaa_and_procedural_aa_switches_and_tiers() {
        // Default and medium keep all 4 upgrades OFF / 1.0 so medium remains 100% bit-identical.
        for line in [&[][..], &["--quality", "medium"]] {
            let a = parse(line);
            assert!(!a.look.aniso_16x && !a.look.sky.cmaa2 && !a.look.procedural_aa, "{line:?}");
            assert!((a.look.sky.render_scale - 1.0).abs() < 1e-6, "{line:?}");
            assert_eq!(a.look.sky.drs_target_fps, 0.0, "{line:?}");
            let j = lighting_json(&a);
            assert_eq!((j["aniso_16x"].as_bool(), j["cmaa2"].as_bool(), j["procedural_aa"].as_bool()), (Some(false), Some(false), Some(false)));
        }

        // Low, high, hyper, and --play-look turn on aniso_16x and procedural_aa while keeping cmaa2 OFF and render_scale == 1.0.
        for line in [&["--quality", "low"][..], &["--quality", "high"], &["--quality", "hyper"], &["--play-look"]] {
            let a = parse(line);
            assert!(a.look.aniso_16x && a.look.procedural_aa, "{line:?}");
            assert!(!a.look.sky.cmaa2 && (a.look.sky.render_scale - 1.0).abs() < 1e-6 && a.look.sky.drs_target_fps == 0.0, "{line:?}");
            let j = lighting_json(&a);
            assert_eq!((j["aniso_16x"].as_bool(), j["cmaa2"].as_bool(), j["procedural_aa"].as_bool()), (Some(true), Some(false), Some(true)));
        }

        // `--metalfx` / `--no-metalfx`: off by default across all tiers & `--play-look`, mutually
        // exclusive with `--cmaa2`, overrides `--tsr`/`--taa`, and `--no-metalfx` restores TSR/TAA.
        for line in [&[][..], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"], &["--play-look"]] {
            let a = parse(line);
            assert!(!a.look.sky.metalfx, "{line:?}: metalfx must default off");
            assert_eq!(lighting_json(&a)["metalfx"].as_bool(), Some(false), "{line:?}");
        }
        let mfx = parse(&["--metalfx"]);
        assert!(mfx.look.sky.metalfx && mfx.look.sky.taa && !mfx.look.sky.tsr && !mfx.look.sky.cmaa2);
        assert!(mfx.look.sky.motion_vectors && mfx.look.sky.taa_polish);
        assert_eq!(lighting_json(&mfx)["metalfx"].as_bool(), Some(true));

        let mfx_play = parse(&["--play-look", "--metalfx"]);
        assert!(mfx_play.look.sky.metalfx && mfx_play.look.sky.taa && !mfx_play.look.sky.tsr && !mfx_play.look.sky.cmaa2);
        let mfx_killed_play = parse(&["--play-look", "--metalfx", "--no-metalfx"]);
        assert!(!mfx_killed_play.look.sky.metalfx && mfx_killed_play.look.sky.tsr && mfx_killed_play.look.sky.taa);
        let mfx_killed_hi = parse(&["--quality", "high", "--metalfx", "--no-metalfx"]);
        assert!(!mfx_killed_hi.look.sky.metalfx && mfx_killed_hi.look.sky.tsr && mfx_killed_hi.look.sky.taa);

        // Mutual exclusion with `--cmaa2` (last flag wins).
        let cmaa_wins = parse(&["--metalfx", "--cmaa2"]);
        assert!(cmaa_wins.look.sky.cmaa2 && !cmaa_wins.look.sky.metalfx && !cmaa_wins.look.sky.taa && !cmaa_wins.look.sky.tsr);
        let mfx_wins = parse(&["--cmaa2", "--metalfx"]);
        assert!(mfx_wins.look.sky.metalfx && !mfx_wins.look.sky.cmaa2 && mfx_wins.look.sky.taa && !mfx_wins.look.sky.tsr);
        let mfx_drs = parse(&["--play-look", "--metalfx", "--dynamic-res", "90"]);
        assert!(mfx_drs.look.sky.metalfx && (mfx_drs.look.sky.drs_target_fps - 90.0).abs() < 1e-6);

        // Kill switches win over high/hyper/--play-look regardless of position.
        let killed = parse(&["--no-aniso-16x", "--no-procedural-aa", "--quality", "hyper"]);
        assert!(!killed.look.aniso_16x && !killed.look.procedural_aa);
        let killed_play = parse(&["--play-look", "--no-aniso-16x", "--no-procedural-aa"]);
        assert!(!killed_play.look.aniso_16x && !killed_play.look.procedural_aa);

        // --cmaa2 disables TAA and TSR when neither is explicitly passed (on medium, high, and --play-look).
        for line in [&["--cmaa2"][..], &["--quality", "high", "--cmaa2"], &["--play-look", "--cmaa2"]] {
            let a = parse(line);
            assert!(a.look.sky.cmaa2 && !a.look.sky.taa && !a.look.sky.tsr, "{line:?}");
            assert_eq!(lighting_json(&a)["cmaa2"], true);
        }
        // Explicit --taa or --tsr always wins alongside --cmaa2.
        let cmaa_taa = parse(&["--cmaa2", "--taa"]);
        assert!(cmaa_taa.look.sky.cmaa2 && cmaa_taa.look.sky.taa && !cmaa_taa.look.sky.tsr);
        let cmaa_tsr = parse(&["--cmaa2", "--tsr"]);
        assert!(cmaa_tsr.look.sky.cmaa2 && cmaa_tsr.look.sky.taa && cmaa_tsr.look.sky.tsr);
        let cmaa_play_tsr = parse(&["--play-look", "--cmaa2", "--tsr"]);
        assert!(cmaa_play_tsr.look.sky.cmaa2 && cmaa_play_tsr.look.sky.taa && cmaa_play_tsr.look.sky.tsr);
        // --no-cmaa2 restores defaults cleanly.
        let cmaa_off = parse(&["--quality", "high", "--cmaa2", "--no-cmaa2"]);
        assert!(!cmaa_off.look.sky.cmaa2 && cmaa_off.look.sky.taa && cmaa_off.look.sky.tsr);

        // Opting in on medium moves only the toggled field.
        let mut a16 = parse(&["--bench", "--aniso-16x"]);
        assert!(a16.look.aniso_16x);
        a16.look.aniso_16x = false;
        assert!(same(&a16, &parse(&["--bench"])));

        let mut paa = parse(&["--bench", "--procedural-aa"]);
        assert!(paa.look.procedural_aa);
        paa.look.procedural_aa = false;
        assert!(same(&paa, &parse(&["--bench"])));

        // --z-stabilize is ON by default across every mode and every quality tier (never turned off by any quality);
        // --no-z-stabilize kills it cleanly anywhere.
        for line in [&[][..], &["--bench"], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"], &["--play-look"]] {
            let a = parse(line);
            assert!(a.look.z_stabilize, "{line:?}");
            assert_eq!(lighting_json(&a)["z_stabilize"].as_bool(), Some(true));
        }
        for line in [&["--no-z-stabilize"][..], &["--no-z-stabilize", "--quality", "low"], &["--no-z-stabilize", "--quality", "hyper"], &["--play-look", "--no-z-stabilize"]] {
            let a = parse(line);
            assert!(!a.look.z_stabilize, "{line:?}");
            assert_eq!(lighting_json(&a)["z_stabilize"].as_bool(), Some(false));
        }
        let mut zs_off = parse(&["--bench", "--no-z-stabilize"]);
        assert!(!zs_off.look.z_stabilize);
        zs_off.look.z_stabilize = true;
        assert!(same(&zs_off, &parse(&["--bench"])));
    }

    #[test]
    fn photoreal_is_opt_in_everywhere_and_bundles_cleanly() {
        let raw = |line: &[&str]| line.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // Opt-in across every tier, plain `--bench`, and `--play-look`.
        for line in [&[][..], &["--bench"], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"], &["--play-look"]] {
            let a = parse(line);
            assert!(!a.look.photoreal, "{line:?} must leave --photoreal off");
            assert_eq!(lighting_json(&a)["photoreal"], false);
        }
        assert!(same(&parse(&["--no-photoreal", "--bench"]), &parse(&["--bench"])), "--no-photoreal keeps plain --bench untouched");
        assert!(same(&parse(&["--play-look", "--no-photoreal"]), &parse(&["--play-look"])), "--no-photoreal restores --play-look baseline");
        assert!(same(&parse(&["--play-look", "--photoreal", "--no-photoreal"]), &parse(&["--play-look"])), "last --no-photoreal wins");

        // Under `--play-look --photoreal`, the full bundle activates and every individual kill switch overrides cleanly.
        let pr = parse(&["--play-look", "--photoreal"]);
        assert!(pr.look.photoreal && pr.look.air_lens && pr.look.cinematic_shaders && pr.look.grade_retune);
        assert_ne!(pr.look.sky.cam_bits & eo_render::cine_post::CAM_BIT_CHROMA, 0);
        assert_eq!(lighting_json(&pr)["photoreal"], true);
        let sf = eo_render::look::ShaderFeatures::of(&pr.look, false, false, false);
        assert!(sf.photoreal && sf.air_lens && sf.cinematic_shaders && sf.grade_retune);
        assert_ne!(sf.camera_bits & eo_render::cine_post::CAM_BIT_CHROMA, 0);

        let ov = parse(&["--play-look", "--photoreal", "--no-air-lens", "--no-cinematic-shaders", "--no-grade-retune", "--no-camera-chroma"]);
        assert!(ov.look.photoreal && !ov.look.air_lens && !ov.look.cinematic_shaders && !ov.look.grade_retune);
        assert_eq!(ov.look.sky.cam_bits & eo_render::cine_post::CAM_BIT_CHROMA, 0);

        // Plain `--bench --photoreal` compiles `SF_PHOTOREAL` in while leaving cinematic-only bundled passes inert on `medium`.
        let bp = parse(&["--bench", "--photoreal"]);
        let bsf = eo_render::look::ShaderFeatures::of(&bp.look, false, false, false);
        assert!(bsf.photoreal && !bsf.cinematic && !bsf.air_lens && !bsf.cinematic_shaders && !bsf.grade_retune);

        // Process-wide bundled flags respect explicit overrides.
        assert!(!photoreal_light_balance(&raw(&["--play-look"]), false));
        assert!(photoreal_light_balance(&raw(&["--play-look", "--photoreal"]), true));
        assert!(!photoreal_light_balance(&raw(&["--play-look", "--photoreal", "--no-light-balance"]), true));
        assert!(photoreal_shade_fix(&raw(&["--play-look", "--photoreal"]), true));
        assert!(!photoreal_shade_fix(&raw(&["--play-look", "--photoreal", "--no-shade-fix"]), true));

        // `--connect` accepts both forms.
        assert!(crate::net::parse_connect_for_test(&["--connect", "local", "--photoreal", "--no-photoreal"].map(String::from)).is_ok());

        // Restore process-wide globals to default off after parsing `--photoreal` in this test.
        eo_render::shade_fix::set_enabled(false);
        eo_render::light_balance::set_enabled(false);
    }
}

/// (eo-ui light_switches) The critic-gated lighting switches' one table, read by `--quality`,
/// the play look and the Settings presets, under the line's `--X` / `--no-X`. Each test sets
/// its own copy of the table on its thread (`TableGuard`), so none depends on today's verdicts.
#[cfg(test)]
mod light_switch_tests {
    use super::*;
    use eo_ui::light_switches::{self as ls, LightSet, TableGuard, Tiers};
    use eo_ui::settings::{FEATURE_PRESETS, Settings};

    fn raw(line: &[&str]) -> Vec<String> {
        line.iter().map(|s| s.to_string()).collect()
    }

    /// The `--shots` / `--bench` parser (main.rs), with `--play-look` the play look.
    fn line(l: &[&str]) -> Args {
        crate::parse_args_from(&raw(l)).unwrap_or_else(|e| panic!("{l:?}: {e:#}"))
    }

    /// `--play`'s own parser (play.rs).
    fn play(l: &[&str]) -> Args {
        crate::play::parse_play_for_test(&raw(&[&["--play"][..], l].concat())).unwrap_or_else(|e| panic!("--play {l:?}: {e:#}"))
    }

    fn settings(preset: &str) -> Settings {
        let mut s = Settings::default();
        s.apply_feature_preset(preset);
        s
    }

    /// The `--ui` window: the stored tier under the line, then the stored features
    /// (ui.rs `Flags::parse_with`).
    fn ui(s: &Settings, l: &[&str]) -> Args {
        let mut a = line(&[&["--quality", s.performance.lighting.as_str()][..], l].concat());
        crate::ui::apply_feature_overrides(s, &raw(l), &mut a, false);
        a
    }

    /// `--play` under stored settings, as ui.rs `apply_play_settings` and the live path of
    /// `apply_live_settings` apply them (without the process-wide switches, which other tests read).
    fn play_with(s: &Settings, l: &[&str]) -> Args {
        let mut a = play(l);
        let mut sw = Switches::default();
        sw.take("--quality", Some(s.performance.lighting.as_str())).unwrap();
        sw.apply(&mut a);
        crate::ui::apply_feature_overrides(s, &raw(l), &mut a, false);
        a
    }

    /// The switches on before the table: each as the line named it, the last of its pair winning
    /// (models.rs read `last_switch(..).unwrap_or(false)`, the parsers' arms the night windows').
    fn named(l: &[&str]) -> LightSet {
        let r = raw(l);
        ls::LIGHT_SWITCHES.iter().enumerate().fold(LightSet::NONE, |v, (i, s)| v.with(i, crate::last_switch_in(&r, s.flag).unwrap_or(false)))
    }

    fn on(a: &Args) -> LightSet {
        a.light.effective()
    }

    const TIERS: [&[&str]; 7] = [&[], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"], &["--play-look"], &["--play-look", "--quality", "hyper"]];
    const EXTRAS: [&[&str]; 6] = [&[], &["--sky-transport"], &["--night-sky", "--no-night-sky"], &["--no-shade-tone", "--shade-tone", "--lit-windows"], &["--lamp-ownership"], &["--source-lighting", "--true-lamp-colour", "--shop-luminance", "--contact-visibility", "--shadow-grain"]];

    /// (a) With the table all off, every tier, the play look and every Settings preset give the
    /// switches the line names and nothing else: the frame before the table.
    #[test]
    fn the_table_all_off_leaves_every_tier_preset_and_the_play_look_as_before() {
        let _t = TableGuard::all_off();
        for extra in EXTRAS {
            let want = named(extra);
            for tier in TIERS {
                let a = line(&[tier, extra].concat());
                assert_eq!(on(&a), want, "{tier:?} {extra:?}");
                assert_eq!((a.look.shop_luminance, a.look.lit_windows), (want.has(ls::SHOP_LUMINANCE), want.has(ls::LIT_WINDOWS)), "{tier:?} {extra:?}");
            }
            let p = play(extra);
            assert_eq!(on(&p), want, "--play {extra:?}");
            assert_eq!((p.look.shop_luminance, p.look.lit_windows), (want.has(ls::SHOP_LUMINANCE), want.has(ls::LIT_WINDOWS)), "--play {extra:?}");
            for preset in FEATURE_PRESETS.iter().map(|p| p.key) {
                let s = settings(preset);
                assert_eq!(on(&ui(&s, extra)), want, "--ui {preset} {extra:?}");
                assert_eq!(on(&play_with(&s, extra)), want, "--play {preset} {extra:?}");
                for sw in ls::LIGHT_SWITCHES {
                    assert!(!s.features.effective_bool(sw.key, &s.performance.lighting, false), "{preset}: {}", sw.flag);
                    assert!(!s.features.effective_bool(sw.key, &s.performance.lighting, true), "{preset} in play: {}", sw.flag);
                }
            }
        }
        for sw in ls::LIGHT_SWITCHES {
            assert!(!Settings::default().features.effective_bool(sw.key, "medium", true), "a fresh install's play: {}", sw.flag);
        }
    }

    /// (b) A switch the table turns on for High and Hyper is on in High, Hyper, the play look and
    /// Max Cinematic, off in Low and Medium (and their presets); `--no-X` turns it off anywhere,
    /// `--X` turns it on anywhere, and a Settings toggle wins over its preset.
    #[test]
    fn a_switch_on_for_high_and_hyper_in_the_table_is_on_there_in_play_and_max_cinematic() {
        let _t = TableGuard::with(&[(ls::SKY_TRANSPORT, Tiers::HIGH_UP), (ls::LIT_WINDOWS, Tiers::HIGH_UP)]);
        let both = LightSet::NONE.with(ls::SKY_TRANSPORT, true).with(ls::LIT_WINDOWS, true);
        let cases: [(&[&str], LightSet); 11] = [
            (&[], LightSet::NONE),
            (&["--quality", "low"], LightSet::NONE),
            (&["--quality", "medium"], LightSet::NONE),
            (&["--quality", "high"], both),
            (&["--quality", "hyper"], both),
            (&["--play-look"], both),
            (&["--play-look", "--quality", "medium"], LightSet::NONE),
            (&["--quality", "hyper", "--no-sky-transport"], LightSet::NONE.with(ls::LIT_WINDOWS, true)),
            (&["--no-sky-transport", "--no-lit-windows", "--play-look"], LightSet::NONE),
            (&["--play-look", "--sky-transport", "--no-sky-transport"], LightSet::NONE.with(ls::LIT_WINDOWS, true)),
            (&["--quality", "low", "--sky-transport"], LightSet::NONE.with(ls::SKY_TRANSPORT, true)),
        ];
        for (l, want) in cases {
            let a = line(l);
            assert_eq!(on(&a), want, "{l:?}");
            assert_eq!(a.look.lit_windows, want.has(ls::LIT_WINDOWS), "{l:?}: the look carries it");
        }
        assert_eq!(on(&play(&[])), both, "--play");
        assert!(play(&[]).look.lit_windows);
        assert_eq!(on(&play(&["--no-lit-windows", "--no-sky-transport"])), LightSet::NONE, "--play --no-X");
        assert_eq!(on(&play(&["--quality", "low"])), LightSet::NONE, "--play --quality low");
        for (preset, want) in [("low", LightSet::NONE), ("medium", LightSet::NONE), ("high", both), ("hyper", both), ("maxCinematic", both)] {
            let s = settings(preset);
            assert_eq!(on(&ui(&s, &[])), want, "--ui {preset}");
            assert_eq!(on(&play_with(&s, &[])), want, "--play {preset}");
            assert_eq!(on(&play_with(&s, &["--no-sky-transport", "--no-lit-windows"])), LightSet::NONE, "--play {preset} --no-X");
            assert_eq!(on(&ui(&s, &["--sky-transport"])), want.with(ls::SKY_TRANSPORT, true), "--ui {preset} --sky-transport");
            assert_eq!(play_with(&s, &[]).look.lit_windows, want.has(ls::LIT_WINDOWS), "--play {preset}: the look carries it");
            for (i, sw) in ls::LIGHT_SWITCHES.iter().enumerate() {
                assert_eq!(s.features.effective_bool(sw.key, &s.performance.lighting, false), want.has(i), "the {preset} preset's row: {}", sw.flag);
            }
        }
        // a Settings toggle wins over its preset, and the line over both
        let mut s = settings("maxCinematic");
        s.features.toggle("skyTransport", &s.performance.lighting.clone(), false);
        assert_eq!(s.features.preset.as_deref(), Some("custom"));
        assert_eq!(on(&ui(&s, &[])), LightSet::NONE.with(ls::LIT_WINDOWS, true), "toggled off under Max Cinematic");
        assert_eq!(on(&ui(&s, &["--sky-transport"])), both, "the line over the toggle");
        let mut s = settings("low");
        s.features.set_bool("skyTransport", Some(true));
        assert_eq!(on(&play_with(&s, &[])), LightSet::NONE.with(ls::SKY_TRANSPORT, true), "toggled on under Low");
        assert_eq!(on(&play_with(&s, &["--no-sky-transport"])), LightSet::NONE, "--no-X over the toggle");
        // a fresh install: the play look's tier; the `--ui` window's default tier (medium) leaves it off
        let fresh = Settings::default();
        assert!(fresh.features.effective_bool("skyTransport", &fresh.performance.lighting, true));
        assert!(!fresh.features.effective_bool("skyTransport", &fresh.performance.lighting, false));
    }

    /// (c) A switch on in the table without what it stands on stays off: the source lighting's
    /// four without it (a `--no-source-lighting` takes them with it), the shop rooms' luminance
    /// without the hybrid rooms. Given on the line, each stays as given, as before.
    #[test]
    fn the_lighting_switches_stand_on_what_they_need() {
        let lamps = LightSet::NONE.with(ls::LAMP_OWNERSHIP, true).with(ls::POOL_RETURN, true).with(ls::CLUSTER_FIT, true).with(ls::TRUE_LAMP_COLOUR, true);
        {
            let _t = TableGuard::with(&[(ls::LAMP_OWNERSHIP, Tiers::HIGH_UP), (ls::POOL_RETURN, Tiers::HIGH_UP), (ls::CLUSTER_FIT, Tiers::HIGH_UP), (ls::TRUE_LAMP_COLOUR, Tiers::HIGH_UP)]);
            assert_eq!(on(&line(&["--quality", "hyper"])), LightSet::NONE, "without the source lighting");
            assert_eq!(on(&line(&["--quality", "hyper", "--source-lighting"])), lamps.with(ls::SOURCE_LIGHTING, true), "with it from the line");
            assert_eq!(on(&ui(&settings("maxCinematic"), &[])), LightSet::NONE, "Max Cinematic without it");
        }
        {
            let _t = TableGuard::with(&[(ls::SOURCE_LIGHTING, Tiers::HIGH_UP), (ls::LAMP_OWNERSHIP, Tiers::HIGH_UP), (ls::POOL_RETURN, Tiers::HIGH_UP), (ls::CLUSTER_FIT, Tiers::HIGH_UP), (ls::TRUE_LAMP_COLOUR, Tiers::HIGH_UP)]);
            assert_eq!(on(&play(&[])), lamps.with(ls::SOURCE_LIGHTING, true));
            assert_eq!(on(&play(&["--no-source-lighting"])), LightSet::NONE, "--no-source-lighting takes its four with it");
            assert_eq!(on(&play(&["--no-source-lighting", "--pool-return"])), LightSet::NONE.with(ls::POOL_RETURN, true), "given: as given (inert, `pool_return_active`)");
            let mut s = settings("hyper");
            s.features.set_bool("sourceLighting", Some(false));
            assert_eq!(on(&play_with(&s, &[])), LightSet::NONE, "a Settings toggle off takes them too");
        }
        {
            let _t = TableGuard::with(&[(ls::SHOP_LUMINANCE, Tiers::HIGH_UP)]);
            let compiled = |a: &Args| (a.look.shop_luminance, eo_render::look::ShaderFeatures::of(&a.look, false, false, false).shop_luminance);
            assert_eq!(compiled(&line(&["--quality", "high"])), (true, false), "no tier sets the hybrid rooms: nothing compiled in");
            assert_eq!(compiled(&line(&["--quality", "high", "--hybrid-rooms"])), (true, true));
            assert_eq!(compiled(&line(&["--play-look"])), (true, true), "beside the play look's hybrid rooms");
            assert_eq!(compiled(&play(&["--no-hybrid-rooms"])), (true, false));
            assert_eq!(compiled(&play(&["--no-shop-luminance"])), (false, false));
        }
    }

    /// The play look draws at the table's `PLAY_TIER` (play.rs `play_tier`).
    #[test]
    fn the_play_look_draws_at_the_tables_play_tier() {
        assert_eq!(line(&["--play-look"]).quality.name(), ls::PLAY_TIER);
        assert_eq!(play(&[]).quality.name(), ls::PLAY_TIER);
    }
}
