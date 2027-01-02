//! (`--rt-scene-match`, off by default in every tier and in the play look) The traced scene holds
//! what the raster draws, so every traced pass (`--rt-shadows`, `--rt-gi`, `--rt-reflect`,
//! `--rt-contact`, `--contact-visibility`, `--path-trace`) tests against the surfaces the camera
//! sees instead of a stand-in offset from them. Three parts, each a bit of [`PARTS_ENV`] (default
//! all):
//!
//! * [`PART_KIT`]: the kit buildings at the rung the raster draws. Under `--glass-rt` (on in the
//!   play look) the traced scene stepped every kit tile down to its mid rung
//!   (`rt_scene::kit_near_for`) while the raster draws the near one, with its window recesses,
//!   piers and awnings. A ray leaving a drawn surface then started inside or beside the flatter
//!   traced copy: a recessed window started its ray behind the mid rung's flat wall (far windows
//!   traced black). With the part on the near rung is traced where it is resident and the mid
//!   rung where it is not, as without `--glass-rt`.
//! * [`PART_STRUCT`]: the grade-separated roads (`--structures`: decks, columns, caps, girders,
//!   tunnel bores) at the level the raster draws. The traced scene held only their static far
//!   level (`LOD_STREET_FAR`, in the static cells) while the raster draws the near level streamed
//!   round the camera; a near column stands inside the far level's coarser one, so its traced
//!   sun shadow covered all but two slivers of the drawn column (the Stockton approach column).
//!   With the part on, each near pack is traced once its upload lands (`RtKey::StructureNear`) and
//!   the far level, its own entry per LOD group (`RtKey::StructureFar`), leaves the traced set
//!   while its group's near pack is built.
//! * [`PART_SKIN`]: the nearest people and animals at their drawn pose. The traced people were
//!   one of five pre-skinned LOD3 poses (idle, two walk frames, sit, talk) a person snapped to,
//!   and the animals were not traced at all: a traced shadow or contact ray from a drawn arm
//!   left a body that was not there (a dark stain on a shirt). With the part on, the people
//!   within the skinned band (`Tiers::ped_radius[1]`, 34 m) and the animals within theirs are
//!   posed each frame on the GPU by `rt_skin.wgsl`, which runs `agents_common.wgsl::ag_pose`,
//!   the function the colour and shadow passes pose them with, at the level of detail the sun
//!   shadow map draws them at, into slots of their own past the shared dynamic pool
//!   (`rt_scene::DYN_TOTAL_WORDS`); each slot's BLAS is built again every frame, or
//!   refitted (`--refit-ray-bodies`), and placed with an identity transform. Everyone further out keeps the quantized pose.
//!
//! Off: the dynamic pool, the geometry table's capacity, the kit rung choice and every pass are
//! today's, so the frame and its cost are unchanged.

use crate::rt_scene::{DYN_GEO_CAP, DYN_IDX_BASE_W, DYN_VERT_BASE_W, LEAF_TOTAL_WORDS, RT_DYN_PART_OPAQUE};
use glam::Vec3;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// The switch and its kill switch (eo-app's parsers accept both; the last one given wins).
pub const SWITCH: &str = "--rt-scene-match";
pub const NO_SWITCH: &str = "--no-rt-scene-match";
pub const SWITCHES: [&str; 4] = [SWITCH, NO_SWITCH, player::ON, player::OFF];

pub(crate) mod player;

/// Which parts run with the switch on (a bit mask; unset: all).
pub const PARTS_ENV: &str = "EO_RT_MATCH_PARTS";
/// The kit buildings at the drawn rung.
pub const PART_KIT: u32 = 1;
/// The nearest people and animals at their drawn pose.
pub const PART_SKIN: u32 = 2;
/// The grade-separated roads at the drawn level.
pub const PART_STRUCT: u32 = 4;
pub const PARTS_ALL: u32 = PART_KIT | PART_SKIN | PART_STRUCT;

static ENABLED: AtomicBool = AtomicBool::new(false);
// Reserve space only on a launch that also requested the paired tree.
// The actual admission is decided later, with the prop library in hand.
static FIG_REQUESTED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Sets the process-wide flag (eo-app, before the renderer, the traced scene or the agents are made).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Sets the flag from a command line: the last of `--rt-scene-match` / `--no-rt-scene-match`, else off.
pub fn set_from_args<S: AsRef<str>>(args: &[S]) {
    player::REQUESTED.store(player::requested(args), Ordering::Relaxed);
    FIG_REQUESTED.store(fig_requested(args), Ordering::Relaxed);
    set_enabled(last_given(args).unwrap_or(false));
}

fn fig_requested<S: AsRef<str>>(args: &[S]) -> bool {
    let last = |on: &str, off: &str| args.iter().rev().find_map(|a| {
        let a = a.as_ref();
        (a == on || a == off).then_some(a == on)
    });
    last("--fig-trace", "--no-fig-trace") == Some(true)
        && last("--fig-assembly", "--no-fig-assembly") == Some(true)
        && last("--nanite-pages", "--no-nanite-pages") == Some(true)
        && last("--nanite-lod", "--no-nanite-lod") == Some(true)
        && last("--shared-geometry", "--no-shared-geometry") != Some(false)
        && last("--virtual-geometry", "--no-virtual-geometry") != Some(false)
}

pub(crate) fn posed_fig() -> bool {
    FIG_REQUESTED.load(Ordering::Relaxed) && skin()
}

/// The last of `--rt-scene-match` / `--no-rt-scene-match` in `args`: on, off or not given.
pub fn last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter().rev().map(|a| a.as_ref()).find(|a| *a == SWITCH || *a == NO_SWITCH).map(|a| a == SWITCH)
}

/// Whether `--rt-scene-match` is on (on this thread: a [`with_enabled`] scope's value, else the process's).
pub fn enabled() -> bool {
    SCOPED.with(|s| s.get()).unwrap_or_else(|| ENABLED.load(Ordering::Relaxed))
}

/// Runs `body` with the flag set to `on` on this thread only (tests).
pub fn with_enabled<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// The parts mask `EO_RT_MATCH_PARTS` names (decimal or `0x` hex), else all.
pub fn parts_from(value: Option<&str>) -> u32 {
    let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) else { return PARTS_ALL };
    let parsed = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(h) => u32::from_str_radix(h, 16).ok(),
        None => v.parse().ok(),
    };
    parsed.map_or(PARTS_ALL, |p| p & PARTS_ALL)
}

/// The parts that run (0 with the switch off).
pub fn parts() -> u32 {
    if !enabled() {
        return 0;
    }
    parts_from(std::env::var(PARTS_ENV).ok().as_deref())
}

/// Whether the kit buildings are traced at the drawn rung.
pub fn kit() -> bool {
    parts() & PART_KIT != 0
}

/// Whether the nearest people and animals are traced at their drawn pose.
pub fn skin() -> bool {
    parts() & PART_SKIN != 0
}

/// Whether the grade-separated roads are traced at the drawn level.
pub fn structures() -> bool {
    parts() & PART_STRUCT != 0
}

// ---------------------------------------------------------------------------------------------
// The skinned slots' layout in the dynamic pool.

/// Slots at most (the hero and near tiers' cap is 24 people; the rest is room for animals).
pub const SKIN_SLOTS: usize = 32;
/// Slots kept for the hero tier (LOD0, within `Tiers::ped_radius[0]`).
pub const HERO_SLOTS: usize = 4;
/// The words past the shared pool the skinned slots may take (24 MiB): their vertices, then their
/// indices. Allocated with the pool when the part is on.
pub const SKIN_REGION_WORDS: usize = 6 * 1024 * 1024;
/// The first word of the skinned vertices: a whole number of 20-byte vertices past the shared pool
/// and the leaf region (`LEAF_TOTAL_WORDS`, kept for `--rt-shadows`), so a slot's vertex index
/// (word / 5) is exact and both regions fit in one buffer when both switches are on.
pub const SKIN_VERT_BASE_W: usize = LEAF_TOTAL_WORDS.div_ceil(5) * 5;
/// The pool's size with the part on.
pub const SKIN_TOTAL_WORDS: usize = SKIN_VERT_BASE_W + SKIN_REGION_WORDS;
/// Optional six extrema, invalid flag and actor per slot. Only use slack
/// after every vertex and index capacity, including paired player spans.
pub(crate) const CARD_BOUNDS_START: usize = SKIN_TOTAL_WORDS - SKIN_SLOTS * 8;

fn card_bounds_fit(layout: &SkinLayout, region: usize) -> bool {
    region >= SKIN_REGION_WORDS && SKIN_VERT_BASE_W + layout.words_used() <= CARD_BOUNDS_START
}
/// The geometry table entries kept for the slots (the last `SKIN_SLOTS` of `DYN_GEO_CAP`).
pub const SKIN_GEO_FIRST: usize = DYN_GEO_CAP - SKIN_SLOTS;

/// One body's level of detail as the slots pose it: the agents' mesh (`GpuMesh`) as a contiguous
/// vertex range, and where its baked colours start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkinKey {
    /// The first agent vertex the mesh's indices reach, and how many vertices follow it.
    pub src_first: u32,
    pub vcount: u32,
    pub first_index: u32,
    pub index_count: u32,
    /// `base_vertex - src_first`: a raw index plus this is slot-local.
    pub index_shift: i32,
    pub col_off: u32,
}

impl SkinKey {
    /// What a refit needs unchanged. The skin pass writes the same indices for equal keys.
    pub(crate) fn mesh(&self) -> crate::rt_scene::refit::Mesh {
        [self.src_first, self.vcount, self.first_index, self.index_count, self.index_shift as u32, self.col_off, 0, 0]
    }
}

/// What the slots can pose (eo-render agents.rs `build_skin_sources`): every person and animal at
/// each level of detail that has a mesh, with per-vertex baked colours (the traced people's bake).
#[derive(Clone, Debug, Default)]
pub struct SkinSources {
    pub(crate) player: Option<player::Source>,
    pub(crate) portrait: Option<PortraitMap>,
    pub(crate) reduced_portrait: Option<PortraitMap>,
    /// `(model, lod)` -> the level's range.
    pub keys: HashMap<(u32, u32), SkinKey>,
    pub colors: Vec<u32>,
    /// Per model: its bounding radius (body frame) and whether it is an animal (eo-agents `CLASS_CREATURE`).
    pub radius: Vec<f32>,
    pub creature: Vec<bool>,
}

/// LOD1 vertices retain the corresponding LOD0 indices through simplification.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PortraitMap {
    model: u32,
    base: u32,
    offset: u32,
    required: u32,
}

impl SkinSources {
    pub(crate) fn map_fitted_actor(&mut self, model: u32, base: u32, vertices: u32, local: &[u32]) {
        self.portrait = self.append_portrait_map(model, base, vertices, local);
    }

    pub(crate) fn map_reduced_actor(&mut self, model: u32, base: u32, vertices: u32, local: &[u32]) {
        if self.portrait.is_some_and(|p| p.model == model && p.base != base) {
            self.reduced_portrait = self.append_portrait_map(model, base, vertices, local);
        }
    }

    fn append_portrait_map(&mut self, model: u32, base: u32, vertices: u32, local: &[u32]) -> Option<PortraitMap> {
        let key = self.keys.get(&(model, 1))?;
        // A skin slot starts at the smallest referenced vertex, which
        // need not be the beginning of the authored mesh.
        let start = usize::try_from(key.index_shift.checked_neg()?).ok()?;
        let map = local.get(start..start + key.vcount as usize)?;
        let &last = map.iter().max()?;
        if last >= vertices || key.vcount > SKIN_MAX_VERTS {
            return None;
        }
        let offset = u32::try_from(self.colors.len()).ok()?;
        offset.checked_add(key.vcount)?;
        // The static colour stream also holds the local source indices,
        // after every model's baked colours. No per-frame map upload.
        self.colors.extend_from_slice(map);
        Some(PortraitMap { model, base, offset, required: last + 1 })
    }
}

/// One agent this frame that the slots could pose (agents.rs `upload`, only with the part on).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinCand {
    /// Stable owner of this body's surface cards across uploads.
    pub card_actor: Option<crate::agents::CardActor>,
    /// Camera tier origin for a player on its dedicated live palette.
    pub player_center: Option<[f32; 3]>,
    /// Its index in this frame's agent buffer (the entry `ag_pose` takes).
    pub agent: u32,
    pub model: u32,
    pub pos: [f32; 3],
    pub scale: f32,
    /// Linear RGB and optional wardrobe code, as in RtPersonInstance.
    pub color_flags: [f32; 4],
}

/// The slots' sizes, fixed when the agents attach (the largest level each slot class takes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkinLayout {
    pub hero_slots: usize,
    pub near_slots: usize,
    /// The hero slots' and the near slots' vertex and index capacity.
    pub hero_v: u32,
    pub hero_i: u32,
    pub near_v: u32,
    pub near_i: u32,
}

impl SkinLayout {
    pub fn slots(&self) -> usize {
        self.hero_slots + self.near_slots
    }

    /// Slot `s`'s capacity (hero slots first).
    pub fn capacity(&self, s: usize) -> (u32, u32) {
        if s < self.hero_slots { (self.hero_v, self.hero_i) } else { (self.near_v, self.near_i) }
    }

    /// Slot `s`'s first vertex word and first index word in the pool (all vertices, then all indices).
    pub fn words(&self, s: usize) -> (usize, usize) {
        let hv = self.hero_v as usize * 5;
        let nv = self.near_v as usize * 5;
        let v = if s < self.hero_slots { SKIN_VERT_BASE_W + s * hv } else { SKIN_VERT_BASE_W + self.hero_slots * hv + (s - self.hero_slots) * nv };
        let i0 = SKIN_VERT_BASE_W + self.hero_slots * hv + self.near_slots * nv;
        let i = if s < self.hero_slots { i0 + s * self.hero_i as usize } else { i0 + self.hero_slots * self.hero_i as usize + (s - self.hero_slots) * self.near_i as usize };
        (v, i)
    }

    /// The words the layout takes past `SKIN_VERT_BASE_W`.
    pub fn words_used(&self) -> usize {
        self.hero_slots * (self.hero_v as usize * 5 + self.hero_i as usize) + self.near_slots * (self.near_v as usize * 5 + self.near_i as usize)
    }

    /// The slot's geometry table entry (`[v_rel, i_rel, part, 0]` as rt_scene.wgsl `rt_hit` reads a dynamic hit).
    pub fn geo_words(&self, s: usize) -> [u32; 4] {
        let (v, i) = self.words(s);
        [((v - DYN_VERT_BASE_W) / 5) as u32, (i - DYN_IDX_BASE_W) as u32, RT_DYN_PART_OPAQUE, 0]
    }

    /// The layout for `src` within `region_words`: hero slots sized for the largest person LOD0,
    /// near slots for the largest of every other level (people's LOD1, animals' LOD0 and LOD1);
    /// as many near slots as fit, up to `SKIN_SLOTS - HERO_SLOTS`. Levels larger than
    /// `max_v` vertices are left to the quantized poses.
    pub fn plan(src: &SkinSources, region_words: usize, max_v: u32) -> SkinLayout {
        let (mut hv, mut hi, mut nv, mut ni) = (0u32, 0u32, 0u32, 0u32);
        for (&(model, lod), k) in &src.keys {
            if k.vcount > max_v {
                continue;
            }
            let creature = src.creature.get(model as usize).copied().unwrap_or(false);
            if lod == 0 && !creature {
                hv = hv.max(k.vcount);
                hi = hi.max(k.index_count);
            } else if lod <= 1 {
                nv = nv.max(k.vcount);
                ni = ni.max(k.index_count);
            }
        }
        let mut l = SkinLayout { hero_slots: if hv > 0 { HERO_SLOTS } else { 0 }, near_slots: 0, hero_v: hv, hero_i: hi, near_v: nv, near_i: ni };
        while l.hero_slots > 0 && l.words_used() > region_words {
            l.hero_slots -= 1;
        }
        if nv > 0 {
            let per = nv as usize * 5 + ni as usize;
            let room = region_words.saturating_sub(l.words_used());
            l.near_slots = (room / per.max(1)).min(SKIN_SLOTS - HERO_SLOTS);
        }
        l
    }
}

/// One posed body this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinPick {
    /// Follows the selected body when camera order or the pose slot changes.
    pub card_actor: Option<crate::agents::CardActor>,
    // (map word offset, dynamic hero vertex base), only for a current live dispatch.
    live: Option<(u32, u32)>,
    pub slot: u32,
    pub agent: u32,
    pub model: u32,
    pub lod: u32,
    pub key: SkinKey,
    pub pos: [f32; 3],
    pub radius: f32,
    pub color_flags: [f32; 4],
}

impl SkinPick {
    /// Number of RT vertices gathered from the current hero skin. Zero for a baked pose.
    pub fn live_vertex_count(&self) -> u32 {
        if self.live.is_some() { self.key.vcount } else { 0 }
    }

    #[cfg(test)]
    pub(crate) fn live_base(&self) -> Option<u32> {
        self.live.map(|(_, base)| base)
    }

    fn use_live_mesh(&mut self, map: PortraitMap, inst: eo_agents::HeroInstanceData) {
        let [base, count, dst, agent] = inst.mesh_slice;
        if self.lod == 1 && self.model == map.model && self.agent == agent && base == map.base
            && inst.pos_scale[..3] == self.pos
            && count >= map.required && dst.checked_add(count).is_some_and(|end| end <= crate::people_hero::HERO_VERTEX_POOL_CAP)
        {
            self.live = Some((map.offset, dst));
        }
    }
}

/// The level the sun shadow map draws a body at (agents_cull.wgsl `ag_tier_by_distance`, a
/// creature's distance scaled to the reference body `AG_CRE_REF_R`), or None past the skinned band.
pub fn drawn_lod(creature: bool, d: f32, body_r: f32, ped_radius: [f32; 4], cre_radius: [f32; 4]) -> Option<u32> {
    let (d, r) = if creature { (d * 0.2 / body_r.max(0.05), cre_radius) } else { (d, ped_radius) };
    if d < r[0] {
        Some(0)
    } else if d < r[1] {
        Some(1)
    } else {
        None
    }
}

/// This frame's posed bodies: the nearest candidates within their skinned band, each at its drawn
/// level (or the next level that has a mesh and fits a slot), hero slots for people at LOD0.
pub fn select(eye: Vec3, cands: &[SkinCand], src: &SkinSources, layout: &SkinLayout, ped_radius: [f32; 4], cre_radius: [f32; 4]) -> Vec<SkinPick> {
    let mut ranked: Vec<(f32, &SkinCand)> = cands.iter().filter(|c| c.scale > 0.0).map(|c| ((Vec3::from(c.pos) - eye).length(), c)).collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.agent.cmp(&b.1.agent)));
    let mut picks = Vec::new();
    let (mut hero_next, mut near_next) = (0usize, layout.hero_slots);
    for (d, c) in ranked {
        if near_next >= layout.slots() && hero_next >= layout.hero_slots {
            break;
        }
        let m = c.model as usize;
        let creature = src.creature.get(m).copied().unwrap_or(false);
        let body_r = src.radius.get(m).copied().unwrap_or(0.5) * c.scale;
        let Some(lod) = drawn_lod(creature, d, body_r, ped_radius, cre_radius) else { continue };
        let fits = |k: &SkinKey, v: u32, i: u32| k.vcount <= v && k.index_count <= i;
        let mut chosen = None;
        if lod == 0 && !creature && hero_next < layout.hero_slots {
            if let Some(k) = src.keys.get(&(c.model, 0)).filter(|k| fits(k, layout.hero_v, layout.hero_i)) {
                chosen = Some((hero_next, 0, *k));
                hero_next += 1;
            }
        }
        if chosen.is_none() && near_next < layout.slots() {
            for l in [lod, 1, 0, 2, 3] {
                if let Some(k) = src.keys.get(&(c.model, l)).filter(|k| fits(k, layout.near_v, layout.near_i)) {
                    chosen = Some((near_next, l, *k));
                    near_next += 1;
                    break;
                }
            }
        }
        if let Some((slot, l, key)) = chosen {
            let card_actor = c.card_actor.filter(|a| !creature && matches!(a, crate::agents::CardActor::Walker(_)));
            picks.push(SkinPick {
                card_actor, live: None, slot: slot as u32, agent: c.agent, model: c.model, lod: l, key,
                pos: c.pos, radius: body_r.max(0.5), color_flags: c.color_flags,
            });
        }
    }
    picks
}

// ---------------------------------------------------------------------------------------------
// The GPU side.

/// rt_skin.wgsl `SkJob` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkJobGpu {
    pub entry: u32,
    pub src_first: u32,
    pub vcount: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub index_shift: u32,
    pub col_off: u32,
    pub out_v: u32,
    pub out_i: u32,
    pub map_offset: u32,
    pub hero_base: u32,
    /// Bit zero selects a live portrait. Card-enabled dispatches carry
    /// the actual pool slot above it, independent of pick ordering.
    pub live: u32,
}
const _: () = assert!(std::mem::size_of::<SkJobGpu>() == 48);

impl SkJobGpu {
    pub fn new(p: &SkinPick, layout: &SkinLayout) -> Self {
        let (v, i) = layout.words(p.slot as usize);
        SkJobGpu {
            entry: p.agent | (p.lod << 28),
            src_first: p.key.src_first,
            vcount: p.key.vcount,
            first_index: p.key.first_index,
            index_count: p.key.index_count,
            index_shift: p.key.index_shift as u32,
            col_off: p.key.col_off,
            out_v: v as u32,
            out_i: i as u32,
            map_offset: p.live.map_or(0, |(offset, _)| offset),
            hero_base: p.live.map_or(0, |(_, base)| base),
            live: u32::from(p.live.is_some()),
        }
    }
}

/// The skin pass's source: the agents' types and posing, then the pass.
pub fn shader_source() -> String {
    skin_shader(false)
}

fn skin_shader(live: bool) -> String {
    skin_variant(live, false)
}

fn skin_variant(live: bool, bounds: bool) -> String {
    let mut src = format!("{}\n{}\n{}", crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl"), crate::wgsl!("rt_skin.wgsl"));
    if !live {
        let start = src.find("// BEGIN LIVE PORTRAIT").unwrap();
        let end = src.find("// END LIVE PORTRAIT").unwrap() + "// END LIVE PORTRAIT".len();
        src.replace_range(start..end, "");
        src = src.replace("sk_live_pose(", "sk_baked_pose(");
    }
    if bounds {
        let first = crate::rt_scene::DYN_GEO_BASE_W + SKIN_GEO_FIRST * crate::rt_scene::DYN_GEO_WORDS;
        crate::rt_waves::swap(&mut src, "words: array<u32>, // sk:pool",
            &format!("words: array<u32, {CARD_BOUNDS_START}>, spans: array<atomic<u32>, {}>,", SKIN_SLOTS * 8));
        crate::rt_waves::swap(&mut src, "// sk:constants", &format!(
            "const SK_CARD_START = {CARD_BOUNDS_START}u; const SK_FIRST_GEO = {first}u;"));
        crate::rt_waves::swap(&mut src, "// sk:point", "sk_bound_point(pose.world);");
        crate::rt_waves::swap(&mut src, "// sk:publish", "sk_publish_bounds(job, k);");
    } else {
        let a = src.find("// BEGIN CARD BOUNDS").unwrap();
        let b = src.find("// END CARD BOUNDS").unwrap() + "// END CARD BOUNDS".len();
        src.replace_range(a..b, "");
    }
    src
}

fn can_bind_live_skin(limits: &wgpu::Limits, bytes: u64) -> bool {
    // Four agent inputs and six skin buffers. ag_visible is not read by ag_pose.
    limits.max_storage_buffers_per_shader_stage >= 10 && limits.max_bindings_per_bind_group >= 6
        && bytes <= u64::from(limits.max_storage_buffer_binding_size)
}

/// What the skin pass reads from the agents (agents.rs `AgentsGpu::rt_skin_inputs`).
pub struct SkinInputs<'a> {
    pub params: &'a wgpu::Buffer,
    pub agents: &'a wgpu::Buffer,
    pub models: &'a wgpu::Buffer,
    pub meshes: &'a wgpu::Buffer,
    pub bones: &'a wgpu::Buffer,
    pub vertices: &'a wgpu::Buffer,
    pub indices: &'a wgpu::Buffer,
    pub sources: &'a SkinSources,
    pub hero_vertices: Option<&'a wgpu::Buffer>,
}

/// The skin pass and its slots (made once, when the agents attach to the traced scene).
pub struct RtSkinGpu {
    pub layout: SkinLayout,
    pub(crate) player_pair: Option<player::Pair>,
    agent_buffer: wgpu::Buffer,
    hero_vertices: Option<wgpu::Buffer>,
    pipeline: wgpu::ComputePipeline,
    bg0: wgpu::BindGroup,
    bg2: wgpu::BindGroup,
    jobs: wgpu::Buffer,
    /// Same storage as binding four. Clear only the reserved tail.
    card_pool: Option<wgpu::Buffer>,
    /// One BLAS a slot, created at the slot's capacity and built or refitted every frame it holds a body.
    pub(crate) blas: Vec<crate::rt_scene::refit::Moving>,
    /// The baked colours' bytes (the pass's own buffer).
    pub color_bytes: u64,
}

/// Upper bound for one ordinary slot. A paired player can borrow two adjacent spans.
pub const SKIN_MAX_VERTS: u32 = 65_536;

impl RtSkinGpu {
    /// The pass over `inp` writing into `dyn_buf` (its words past `SKIN_VERT_BASE_W`), or None when
    /// nothing fits.
    pub fn new(device: &wgpu::Device, dyn_buf: &wgpu::Buffer, inp: &SkinInputs<'_>) -> Option<Self> {
        Self::new_for_scene(device, dyn_buf, inp, false)
    }

    pub(crate) fn new_for_scene(
        device: &wgpu::Device, dyn_buf: &wgpu::Buffer, inp: &SkinInputs<'_>, cards: bool,
    ) -> Option<Self> {
        let region = (dyn_buf.size() as usize / 4).saturating_sub(SKIN_VERT_BASE_W).min(SKIN_REGION_WORDS);
        let layout = SkinLayout::plan(inp.sources, region, SKIN_MAX_VERTS);
        if layout.slots() == 0 {
            return None;
        }
        use wgpu::util::DeviceExt;
        let hero_vertices = inp.hero_vertices.filter(|buf| can_bind_live_skin(&device.limits(), buf.size()));
        let bounds = cards && card_bounds_fit(&layout, region);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt-skin"), source: wgpu::ShaderSource::Wgsl(skin_variant(hero_vertices.is_some(), bounds).into()),
        });
        let cs = wgpu::ShaderStages::COMPUTE;
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty, count: None };
        let mut layout0 = vec![e(0, sbuf(true)), e(1, sbuf(true)), e(2, sbuf(true)), e(3, sbuf(true)), e(4, sbuf(false))];
        if hero_vertices.is_some() {
            layout0.push(e(5, sbuf(true)));
        }
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-skin-bgl0"), entries: &layout0,
        });
        let bgl2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-skin-bgl2"),
            entries: &[e(0, ubuf), e(1, sbuf(true)), e(2, sbuf(true)), e(3, sbuf(true)), e(4, sbuf(true))],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("rt-skin-layout"), bind_group_layouts: &[Some(&bgl0), None, Some(&bgl2)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt-skin"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("rt_skin"),
            compilation_options: Default::default(),
            cache: None,
        });
        let jobs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-skin-jobs"),
            size: (SKIN_SLOTS * std::mem::size_of::<SkJobGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let colors: &[u32] = if inp.sources.colors.is_empty() { &[0] } else { &inp.sources.colors };
        let color_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rt-skin-colours"), contents: bytemuck::cast_slice(colors), usage: wgpu::BufferUsages::STORAGE });
        fn bge(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
        }
        let mut buffers0 = vec![bge(0, &jobs), bge(1, inp.vertices), bge(2, inp.indices), bge(3, &color_buf), bge(4, dyn_buf)];
        if let Some(buf) = hero_vertices {
            buffers0.push(bge(5, buf));
        }
        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt-skin-bg0"), layout: &bgl0, entries: &buffers0,
        });
        let bg2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt-skin-bg2"),
            layout: &bgl2,
            entries: &[bge(0, inp.params), bge(1, inp.agents), bge(2, inp.models), bge(3, inp.meshes), bge(4, inp.bones)],
        });
        let player_pair = player::Pair::plan(inp.sources, &layout);
        let blas = (0..layout.slots())
            .map(|s| {
                let (v, i) = player::blas_capacity(&layout, player_pair, s);
                crate::rt_scene::refit::Moving::new(device, "rt-skin-blas", s, size_descriptor(v, i))
            })
            .collect();
        Some(RtSkinGpu { layout, player_pair, card_pool: bounds.then(|| dyn_buf.clone()), agent_buffer: inp.agents.clone(), hero_vertices: hero_vertices.cloned(), pipeline, bg0, bg2, jobs, blas, color_bytes: color_buf.size() })
    }

    /// A lab library swap does not rebind the traced scene. Never combine a
    /// new actor's upload with the previous library's buffer or index map.
    pub(crate) fn owns(&self, inputs: &SkinInputs<'_>) -> bool {
        &self.agent_buffer == inputs.agents
    }

    pub(crate) fn gather_portrait(&self, agents: &crate::agents::AgentsGpu, picks: &mut [SkinPick]) {
        let Some(bound) = self.hero_vertices.as_ref() else { return };
        let Some(hero) = agents.hero().filter(|h| agents.enabled() && h.skinned_vertex_buffer() == bound) else { return };
        let Some(inputs) = agents.rt_skin_inputs() else { return };
        for map in [inputs.sources.portrait, inputs.sources.reduced_portrait].into_iter().flatten() {
            let Some(inst) = hero.traced_portrait(map.model, map.base) else { continue };
            for pick in picks.iter_mut() {
                pick.use_live_mesh(map, inst);
            }
        }
    }

    /// Poses `picks` into their slots (before the frame's BLAS builds, in the same encoder).
    pub fn dispatch(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, picks: &[SkinPick], lts: crate::lighting::Ts<'_>) {
        if picks.is_empty() {
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_RT_SKIN, "rt-skin (idle)");
            return;
        }
        let mut jobs: Vec<SkJobGpu> = picks.iter().map(|p| SkJobGpu::new(p, &self.layout)).collect();
        if let Some(pool) = &self.card_pool {
            enc.clear_buffer(pool, (CARD_BOUNDS_START * 4) as u64, Some((SKIN_SLOTS * 8 * 4) as u64));
            for (job, pick) in jobs.iter_mut().zip(picks) {
                job.live |= pick.slot << 1;
            }
        }
        queue.write_buffer(&self.jobs, 0, bytemuck::cast_slice(&jobs));
        let work = picks.iter().map(|p| p.key.vcount.max(p.key.index_count)).max().unwrap_or(0);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rt-skin"), timestamp_writes: crate::lighting::compute_writes(lts, crate::lighting::Q_RT_SKIN) });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bg0, &[]);
        pass.set_bind_group(2, &self.bg2, &[]);
        pass.dispatch_workgroups(work.div_ceil(64), picks.len() as u32, 1);
    }

    /// The slots' triangle capacity (what their BLASes were created for).
    pub fn capacity_triangles(&self) -> u64 {
        (0..self.layout.slots()).map(|s| player::blas_capacity(&self.layout, self.player_pair, s).1 as u64 / 3).sum()
    }
}

/// A slot's BLAS geometry: opaque, `Float32x3` positions in the pool's 20-byte vertices, u32 indices.
pub fn size_descriptor(vertex_count: u32, index_count: u32) -> wgpu::BlasTriangleGeometrySizeDescriptor {
    wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count,
        index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some(index_count),
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posed_fig_requires_paired_geometry() {
        const ALL: [&str; 4] = ["--fig-assembly", "--nanite-pages", "--nanite-lod", "--fig-trace"];
        assert!(fig_requested(&ALL));
        for i in 0..ALL.len() {
            let mut one_missing = ALL;
            one_missing[i] = "--other";
            assert!(!fig_requested(&one_missing));
        }
        for off in ["--no-fig-trace", "--no-nanite-pages", "--no-nanite-lod", "--no-fig-assembly", "--no-virtual-geometry", "--no-shared-geometry"] {
            let mut args = ALL.to_vec();
            args.push(off);
            assert!(!fig_requested(&args));
            args.push(match off {
                "--no-fig-trace" => "--fig-trace",
                "--no-virtual-geometry" => "--virtual-geometry",
                "--no-shared-geometry" => "--shared-geometry",
                "--no-nanite-pages" => ALL[1],
                "--no-nanite-lod" => ALL[2],
                _ => ALL[0],
            });
            assert!(fig_requested(&args));
        }
    }

    #[test]
    fn switch_parses_last_wins() {
        assert_eq!(last_given::<&str>(&[]), None);
        assert_eq!(last_given(&["--play-look", "--rt-scene-match"]), Some(true));
        assert_eq!(last_given(&["--rt-scene-match", "--no-rt-scene-match"]), Some(false));
        assert_eq!(last_given(&["--no-rt-scene-match", "--rt-shadows", "--rt-scene-match"]), Some(true));
        assert_eq!(last_given(&["--rt-scene-matches"]), None);
    }

    #[test]
    fn off_runs_no_part() {
        with_enabled(false, || {
            assert_eq!(parts(), 0);
            assert!(!kit());
            assert!(!skin());
            assert!(!structures());
        });
    }

    #[test]
    fn parts_mask_parses() {
        assert_eq!(parts_from(None), PARTS_ALL);
        assert_eq!(parts_from(Some("")), PARTS_ALL);
        assert_eq!(parts_from(Some("1")), PART_KIT);
        assert_eq!(parts_from(Some("2")), PART_SKIN);
        assert_eq!(parts_from(Some("4")), PART_STRUCT);
        assert_eq!(parts_from(Some("0x7")), PARTS_ALL);
        assert_eq!(parts_from(Some("0")), 0);
        assert_eq!(parts_from(Some("24")), 0, "unknown bits are dropped");
        assert_eq!(parts_from(Some("junk")), PARTS_ALL);
    }

    #[test]
    fn slots_sit_past_the_shared_pool_on_whole_vertices() {
        assert!(SKIN_VERT_BASE_W >= crate::rt_scene::DYN_TOTAL_WORDS);
        assert_eq!(SKIN_VERT_BASE_W % 5, 0);
        assert_eq!((SKIN_VERT_BASE_W - DYN_VERT_BASE_W) % 5, 0);
        let l = SkinLayout { hero_slots: 2, near_slots: 3, hero_v: 100, hero_i: 300, near_v: 40, near_i: 90 };
        let mut spans = vec![];
        for s in 0..l.slots() {
            let (v, i) = l.words(s);
            let (cv, ci) = l.capacity(s);
            assert_eq!(v % 5, 0, "slot {s} vertices on a whole vertex");
            spans.push((v, v + cv as usize * 5));
            spans.push((i, i + ci as usize));
            let g = l.geo_words(s);
            assert_eq!(DYN_VERT_BASE_W + g[0] as usize * 5, v);
            assert_eq!(DYN_IDX_BASE_W + g[1] as usize, i);
        }
        spans.sort();
        for w in spans.windows(2) {
            assert!(w[0].1 <= w[1].0, "slots overlap: {w:?}");
        }
        assert_eq!(spans.first().unwrap().0, SKIN_VERT_BASE_W);
        assert_eq!(spans.last().unwrap().1, SKIN_VERT_BASE_W + l.words_used());
        assert!(SKIN_TOTAL_WORDS * 4 <= 128 << 20, "the pool stays within the default storage binding limit");
    }

    fn sources() -> SkinSources {
        let k = |vcount: u32, tris: u32| SkinKey { src_first: 0, vcount, first_index: 0, index_count: tris * 3, index_shift: 0, col_off: 0 };
        let mut keys = HashMap::new();
        keys.insert((0, 0), k(9000, 12000)); // a person
        keys.insert((0, 1), k(3000, 4000));
        keys.insert((0, 2), k(900, 1000));
        keys.insert((1, 0), k(2500, 3000)); // a dog
        keys.insert((2, 1), k(200_000, 300_000)); // too large for a slot
        SkinSources { player: None, portrait: None, reduced_portrait: None, keys, colors: vec![], radius: vec![0.9, 0.4, 0.9], creature: vec![false, true, false] }
    }

    #[test]
    fn plan_sizes_hero_and_near_slots_within_the_region() {
        let src = sources();
        let l = SkinLayout::plan(&src, SKIN_REGION_WORDS, SKIN_MAX_VERTS);
        assert_eq!((l.hero_v, l.hero_i), (9000, 36000));
        assert_eq!((l.near_v, l.near_i), (3000, 12000), "people's LOD1 and the dog's LOD0; the oversize level is left out");
        assert_eq!(l.hero_slots, HERO_SLOTS);
        assert_eq!(l.near_slots, SKIN_SLOTS - HERO_SLOTS);
        assert!(l.words_used() <= SKIN_REGION_WORDS);
        let small = SkinLayout::plan(&src, 4 * (9000 * 5 + 36000) + 3 * (3000 * 5 + 12000), SKIN_MAX_VERTS);
        assert_eq!((small.hero_slots, small.near_slots), (4, 3), "as many near slots as fit");
    }

    #[test]
    fn select_takes_the_nearest_at_the_drawn_level() {
        let src = sources();
        let l = SkinLayout { hero_slots: 1, near_slots: 2, hero_v: 9000, hero_i: 36000, near_v: 3000, near_i: 12000 };
        let ped = [6.0, 34.0, 145.0, 240.0];
        let cre = [1.5, 6.0, 20.0, 60.0];
        let c = |agent, model, x: f32| SkinCand { card_actor: None, player_center: None, agent, model, pos: [x, 0.0, 0.0], scale: 1.0, color_flags: [1., 1., 1., if model == 0 { agent as f32 } else { 0. }] };
        let cands = [c(5, 0, 20.0), c(1, 0, 2.0), c(2, 0, 3.0), c(3, 1, 4.0), c(4, 0, 50.0), c(6, 2, 1.0)];
        let picks = select(Vec3::ZERO, &cands, &src, &l, ped, cre);
        let got: Vec<(u32, u32, u32)> = picks.iter().map(|p| (p.agent, p.slot, p.lod)).collect();
        // agent 6's levels are too large; agent 1 takes the hero slot at LOD0; agent 2 (also within
        // the hero radius) falls to a near slot at LOD1; the dog at 4 m is past its LOD0 tier
        // (4 * 0.2 / 0.4 = 2 m > 1.5 m) and has no LOD1, so it takes LOD0 in the last near slot;
        // agent 5 finds no slot left; agent 4 is past the skinned band.
        assert_eq!(picks.iter().map(|p| p.color_flags[3]).collect::<Vec<_>>(), vec![1., 2., 0.]);
        assert_eq!(got, vec![(1, 0, 0), (2, 1, 1), (3, 2, 0)]);
        assert!(select(Vec3::ZERO, &cands, &src, &SkinLayout::default(), ped, cre).is_empty());
    }

    #[test]
    fn card_actor_follows_the_body_across_pose_slots_without_changing_gpu_jobs() {
        use crate::agents::CardActor::{Vehicle, Walker};
        let src = sources();
        let layout = SkinLayout { hero_slots: 1, near_slots: 3, hero_v: 9000, hero_i: 36000, near_v: 3000, near_i: 12000 };
        let body = |agent, model, x, actor| SkinCand {
            card_actor: Some(actor), player_center: None, agent, model,
            pos: [x, 0., 0.], scale: 1., color_flags: [1.; 4],
        };
        let actors = [body(0, 0, 3., Walker(90)), body(1, 0, 1., Walker(50)),
                      body(2, 0, 2., Vehicle(90)), body(3, 1, 4., Walker(10))];
        let choose = |eye| select(eye, &actors, &src, &layout, [6., 34., 145., 240.], [1.5, 6., 20., 60.]);
        let left = choose(Vec3::ZERO);
        let right = choose(Vec3::X * 5.);
        let hero = |picks: &[SkinPick]| picks.iter().find(|p| p.slot == 0).unwrap().card_actor;
        assert_eq!(hero(&left), Some(Walker(50)));
        assert_eq!(hero(&right), Some(Walker(90)));
        for picks in [&left, &right] {
            assert_eq!(picks.len(), 4);
            for p in picks {
                let actor = match p.agent { 0 => Some(Walker(90)), 1 => Some(Walker(50)), _ => None };
                assert_eq!(p.card_actor, actor);
                let job = SkJobGpu::new(p, &layout);
                let anonymous = SkJobGpu::new(&SkinPick { card_actor: None, ..*p }, &layout);
                assert_eq!(bytemuck::bytes_of(&job), bytemuck::bytes_of(&anonymous));
            }
        }
    }

    #[test]
    fn drawn_lod_follows_the_shadow_casters_tiers() {
        let ped = [6.0, 34.0, 145.0, 240.0];
        let cre = [1.5, 6.0, 20.0, 60.0];
        assert_eq!(drawn_lod(false, 5.9, 0.9, ped, cre), Some(0));
        assert_eq!(drawn_lod(false, 6.0, 0.9, ped, cre), Some(1));
        assert_eq!(drawn_lod(false, 34.0, 0.9, ped, cre), None);
        // a creature twice the reference radius keeps each tier twice as far out.
        assert_eq!(drawn_lod(true, 2.9, 0.4, ped, cre), Some(0));
        assert_eq!(drawn_lod(true, 11.9, 0.4, ped, cre), Some(1));
        assert_eq!(drawn_lod(true, 12.1, 0.4, ped, cre), None);
    }

    #[test]
    fn fitted_lod1_uses_compacted_live_vertices_only_for_the_matching_walker() {
        let mut src = sources();
        // The first two vertices aren't referenced. Two UV samples
        // intentionally reuse a single LOD0 source vertex.
        src.keys.remove(&(0, 0));
        let key = src.keys.get_mut(&(0, 1)).unwrap();
        key.index_shift = -2;
        key.vcount = 3;
        key.index_count = 3;
        src.colors.extend([10, 20, 30]);
        src.map_fitted_actor(0, 140, 88, &[3, 5, 14, 72, 14]);
        let map = src.portrait.unwrap();
        let layout = SkinLayout::plan(&src, SKIN_REGION_WORDS, SKIN_MAX_VERTS);
        let walker = SkinCand { card_actor: Some(crate::agents::CardActor::Walker(72)), player_center: None, agent: 32, model: 0, pos: [1., 2., -3.], scale: 1., color_flags: [1., 1., 1., 0.] };
        let pick = select(Vec3::ZERO, &[walker], &src, &layout, [6., 34., 145., 240.], [0.; 4])[0];
        let inst = eo_agents::HeroInstanceData {
            mesh_slice: [140, 88, 1000, walker.agent], pos_scale: [1., 2., -3., 1.], ..Default::default()
        };
        let mut accepted = pick;
        accepted.use_live_mesh(map, inst);
        assert_eq!(accepted.card_actor, walker.card_actor);
        let job = SkJobGpu::new(&accepted, &layout);
        let start = job.map_offset as usize;
        assert_eq!(accepted.live_vertex_count(), 3);
        assert_eq!(job.live, 1);
        assert_eq!(src.colors[start..start + 3].iter().map(|v| v + job.hero_base).collect::<Vec<_>>(), [1014, 1072, 1014]);
        assert_eq!(&src.colors[..3], &[10, 20, 30]);

        // The compact mesh has a different ordering. Its map must neither
        // replace the original nor claim vertices from a previous upload.
        src.map_reduced_actor(0, 340, 23, &[7, 2, 4, 22, 4]);
        let near = src.reduced_portrait.unwrap();
        let mut compact = pick;
        compact.use_live_mesh(near, inst);
        assert_eq!(compact.live_vertex_count(), 0);
        compact.use_live_mesh(near, eo_agents::HeroInstanceData { mesh_slice: [340, 23, 7, walker.agent], ..inst });
        let job = SkJobGpu::new(&compact, &layout);
        let at = job.map_offset as usize;
        assert_eq!(job.live, 1);
        assert_eq!(src.colors[at..at + 3].iter().map(|v| v + job.hero_base).collect::<Vec<_>>(), [11, 29, 11]);
        assert_eq!(src.portrait.unwrap().offset, map.offset);

        // A stale selection, a truncated upload or a corrupt destination
        // must retain the original baked job with no access to hero data.
        let baked = SkJobGpu::new(&pick, &layout);
        for slice in [[140, 88, 1000, 1], [10, 88, 1000, 32], [140, 72, 1000, 32], [140, 88, u32::MAX, 32]] {
            let mut rejected = pick;
            rejected.use_live_mesh(map, eo_agents::HeroInstanceData { mesh_slice: slice, ..inst });
            assert_eq!(rejected.live_vertex_count(), 0);
            assert_eq!(bytemuck::bytes_of(&SkJobGpu::new(&rejected, &layout)), bytemuck::bytes_of(&baked));
        }
        for mut stale in [SkinPick { pos: [9.; 3], ..pick }, SkinPick { model: 8, ..pick }, SkinPick { lod: 0, ..pick }] {
            stale.use_live_mesh(map, inst);
            assert_eq!(stale.live_vertex_count(), 0);
        }
    }

    #[test]
    fn fitted_skin_rejects_incomplete_and_out_of_bounds_maps() {
        let mut src = sources();
        src.keys.get_mut(&(0, 1)).unwrap().vcount = 3;
        src.map_fitted_actor(0, 5, 60, &[0, 1]);
        src.map_fitted_actor(0, 5, 60, &[0, 1, 60]);
        assert!(src.portrait.is_none());
        assert!(src.colors.is_empty());
    }

    #[test]
    fn fitted_skin_respects_device_binding_limits() {
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffers_per_shader_stage = 10;
        let bytes = u64::from(limits.max_storage_buffer_binding_size);
        assert!(can_bind_live_skin(&limits, bytes));
        assert!(!can_bind_live_skin(&limits, bytes + 1));
        limits.max_storage_buffers_per_shader_stage = 9;
        assert!(!can_bind_live_skin(&limits, bytes));
    }

    #[test]
    fn lumen_skin_bounds_use_only_unallocated_words_and_validate_both_palettes() {
        let mut layout = SkinLayout { hero_slots: 1, near_slots: 0, hero_v: 100, hero_i: 0, near_v: 0, near_i: 0 };
        layout.hero_i = (CARD_BOUNDS_START - SKIN_VERT_BASE_W - layout.words_used()) as u32;
        assert!(card_bounds_fit(&layout, SKIN_REGION_WORDS));
        assert!(!card_bounds_fit(&layout, SKIN_REGION_WORDS - 1));
        layout.hero_i += 1;
        assert!(!card_bounds_fit(&layout, SKIN_REGION_WORDS));
        for live in [false, true] {
            let src = skin_variant(live, true);
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("skin projection validate: {e:?}"));
        }
    }

    #[test]
    fn fitted_skin_shader_validates() {
        let src = skin_shader(true);
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("live rt_skin validate: {e:?}"));
    }

    #[test]
    fn skin_shader_validates() {
        let src = shader_source();
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("rt_skin validate: {e:?}"));
        assert!(src.contains("let pose = ag_pose(job.entry"), "the pass poses with the raster's own function");
    }
}
