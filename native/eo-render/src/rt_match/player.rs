//! The generated player uses the ordinary agent draw with a dedicated live
//! palette. Its LOD0 can exceed a hero slot even when that slot is empty.
use super::{SkinCand, SkinKey, SkinLayout, SkinPick, SkinSources};
use glam::Vec3;
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) const ON: &str = "--rt-player-lod";
pub(super) const OFF: &str = "--no-rt-player-lod";
pub(super) static REQUESTED: AtomicBool = AtomicBool::new(false);

pub(super) fn requested<S: AsRef<str>>(args: &[S]) -> bool {
    args.iter().rev().map(|a| a.as_ref()).find(|a| *a == ON || *a == OFF) == Some(ON)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Source {
    pub(crate) model: u32,
    center: [f32; 3],
    pub(crate) meshes: [u32; 2],
    pub(crate) palette: u32,
    pub(crate) joints: u32,
    pub(crate) enabled: bool,
}

impl Source {
    pub(crate) fn new(lib: &eo_agents::library::Library) -> Option<Self> {
        let enabled = enabled();
        if (!enabled && !witness()) || lib.generator.is_none() {
            return None;
        }
        let (model, palette, joints) = lib.hero_locomotion.as_ref().map(|h| (h.model, h.palette, h.joints))
            .or_else(|| lib.player_live_rig.as_ref().map(|r| (r.model, r.palette, r.joints)))?;
        let m = lib.models.get(model as usize)?;
        let meshes = [m.meshes[0], m.meshes[1]];
        for id in meshes {
            if lib.meshes.get(id as usize)?.pad != [palette, joints, 1] {
                return None;
            }
        }
        (m.class == eo_agents::CLASS_PERSON && joints > 0)
            .then_some(Self { model, center: m.center, meshes, palette, joints, enabled })
    }

    /// Match agents_cull::ag_sphere. The camera chooses the tier from
    /// the rotated model centre, while ordinary RT selection ranks feet.
    pub(crate) fn camera_center(self, a: &eo_agents::GpuAgent) -> Option<[f32; 3]> {
        if self.model != a.model || a.clip == eo_agents::occupants::CABIN_CLIP
            || a.flags & (eo_agents::AGENT_PLAYER | eo_agents::AGENT_HERO_CLAIMED) != eo_agents::AGENT_PLAYER {
            return None;
        }
        let v = Vec3::from(self.center) * a.scale;
        let q = Vec3::from_slice(&a.rot);
        let t = 2.0 * q.cross(v);
        Some((Vec3::from(a.pos) + (v + a.rot[3] * t + q.cross(t))).to_array())
    }
}

/// One BLAS can accept a larger build. The vertex and index spans of
/// the final hero both end at the start of the first near slot. Never
/// enlarge a regular slot or change its address in the geometry table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pair {
    hero: u32,
    key: SkinKey,
    model: u32,
}

impl Pair {
    pub(super) fn plan(src: &SkinSources, layout: &SkinLayout) -> Option<Self> {
        let p = src.player.filter(|p| p.enabled)?;
        let hero = layout.hero_slots.checked_sub(1)?;
        let key = *src.keys.get(&(p.model, 0))?;
        if layout.near_slots == 0 || key.vcount <= super::SKIN_MAX_VERTS
            || key.vcount > layout.hero_v.checked_add(layout.near_v)?
            || key.index_count > layout.hero_i.checked_add(layout.near_i)?
        {
            return None;
        }
        Some(Self { hero: hero as u32, key, model: p.model })
    }

    /// The grove snapshot and normal render selection both charge base
    /// geometry. No priority is reserved for the optional upgrade.
    pub(crate) fn offer(self, picks: &[SkinPick], c: SkinCand, eye: Vec3, radius: f32,
        lts: crate::lighting::Ts<'_>) -> Option<Pending> {
        if c.model != self.model || !(Vec3::from(c.player_center?).distance(eye) < radius)
            || picks.iter().any(|p| p.slot == self.hero) {
            return None;
        }
        let i = picks.iter().position(|p| p.agent == c.agent && p.model == c.model
            && p.slot > self.hero && p.lod == 1 && p.live.is_none())?;
        let extra = (self.key.index_count / 3).checked_sub(picks[i].key.index_count / 3)?;
        Some(Pending { index: i, pair: self, extra: extra.into(), lts: lts.map(|(q, n)| (q.clone(), n)) })
    }
}

/// Only this frame's dispatch can spend leftover triangles. Retain the
/// timestamp pair so the full dispatch is measured once on either result.
pub(crate) struct Pending {
    index: usize,
    pair: Pair,
    extra: u64,
    pub(crate) lts: Option<(wgpu::QuerySet, u32)>,
}

impl Pending {
    pub(crate) fn admit(&self, picks: &mut [SkinPick], limit: u64, already_charged: u64) -> u64 {
        if self.extra == 0 || self.extra > limit.saturating_sub(already_charged) {
            return 0;
        }
        let free = picks[self.index].slot;
        if let Some(other) = picks.iter_mut().find(|p| p.slot == self.pair.hero + 1) {
            other.slot = free;
        }
        let p = &mut picks[self.index];
        p.slot = self.pair.hero;
        p.lod = 0;
        p.key = self.pair.key;
        self.extra
    }
}

pub(super) fn blas_capacity(layout: &SkinLayout, pair: Option<Pair>, slot: usize) -> (u32, u32) {
    let (v, i) = layout.capacity(slot);
    match pair.filter(|p| p.hero as usize == slot) {
        Some(p) => (v.max(p.key.vcount), i.max(p.key.index_count)),
        None => (v, i),
    }
}

pub(crate) mod admission;
mod probe;
pub(crate) use probe::Probe;

#[cfg(test)]
thread_local! {
    // Both explicit switch settings retain the camera witness.
    static TEST_PLAYER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_PLAYER.get() { return enabled; }
    REQUESTED.load(Ordering::Relaxed)
}

pub(crate) fn witness() -> bool {
    #[cfg(test)]
    if TEST_PLAYER.get().is_some() { return true; }
    std::env::var("EO_RT_PLAYER_WITNESS").is_ok_and(|s| s == "1")
}

#[cfg(test)]
pub(crate) fn with_player<T>(switch: &str, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) { TEST_PLAYER.set(self.0); }
    }
    let _reset = Reset(TEST_PLAYER.replace(Some(requested(&[switch]))));
    f()
}

#[cfg(test)]
mod tests;
