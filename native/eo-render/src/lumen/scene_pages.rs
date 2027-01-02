//! Stable card residency for the first visibility query. Shading, shadow
//! queries and radiosity always run against the current frame.
use super::{Instance, MESHES, Owner, PAGES, RES, SLOTS};
use std::collections::BTreeMap;

pub(super) const BYTES: u64 =
    PAGES as u64 * RES as u64 * RES as u64 * crate::rt_waves::RECORD_BYTES;

pub(super) fn supported() -> bool {
    crate::rt_waves::storable()
}

// Slot, signed direction, center and extent. The complete input snapshot
// below also covers every occluder, including unselected instances.
type Projection = [u32; 8];
const REUSED: u32 = 1 << 8;
const MASKED: u32 = 1 << 9;
const MASKED_BOUNCE: u32 = 1 << 10;

pub(super) fn raster_eligible(slot_face: u32, slot: u32) -> bool {
    slot_face & (255 | REUSED | MASKED) == slot
}

pub(crate) enum CardMask {
    Opaque,
    Masked,
    VertexEdit,
}

use crate::rt_scene::RtKey;
use glam::Vec3;
const _: () = assert!(MESHES < REUSED);

#[derive(Default)]
pub(super) struct History {
    scene: Vec<Instance>,
    // The mask registry follows scene registrations across directory rebuilds.
    // False means a pose edit revoked the published bounds.
    masks: BTreeMap<RtKey, bool>,
    blockers: Vec<Instance>,
    pub(super) masked_pages: u32,
    pub(super) direct_history: u32,
    direct_retained: u32,
    direct_eligible: u32,
    slots: BTreeMap<Projection, u32>,
    filled: bool,
    retained: u32,
    pub(super) persistent: u32,
    pub(super) fallback: Option<&'static str>,
    pub(super) reused: u32,
    pub(super) captured: u32,
    pub(super) total_reused: u64,
    pub(super) retained_after_sync: u64,
    synced: bool,
    pub(super) total_captured: u64,
    pub(super) evicted: u64,
}

impl History {
    /// Only explicit card readbacks need the inverse of the resident map.
    /// Preserve the exact float bits. Two different projections of one face
    /// can share a mesh and can trade physical slots when the camera moves.
    pub(super) fn projections(&self, count: usize) -> Vec<Option<Projection>> {
        let mut by_page = vec![None; count];
        for (&key, &page) in &self.slots {
            by_page[page as usize] = Some(key);
        }
        by_page
    }

    pub(super) fn register_mask(&mut self, key: RtKey, change: CardMask) {
        match change {
            CardMask::Opaque => { self.masks.remove(&key); }
            CardMask::Masked => { self.masks.insert(key, true); }
            CardMask::VertexEdit => {
                if let Some(known) = self.masks.get_mut(&key) { *known = false; }
            }
        }
    }

    pub(super) fn masked_sources(&self) -> usize { self.blockers.len() }

    // Multiple bounces can travel beyond a single page or trace radius.
    // Discard the previous indirect bank unless the entire scene is known.
    pub(super) fn indirect_veto(&self) -> u32 {
        if !self.blockers.is_empty() || self.scene.is_empty() { 8 } else { 0 }
    }

    /// Changing the first-hit provider retires its visibility and direct
    /// history without forgetting unselected blockers or the source list.
    pub(super) fn forget_projections(&mut self) {
        self.evicted += self.slots.len() as u64;
        self.slots.clear();
        self.filled = false;
        self.retained = 0;
        self.direct_history = 0;
        self.direct_retained = 0;
    }

    pub(super) fn invalidate(&mut self) {
        self.blockers.clear();
        self.masked_pages = 0;
        self.forget_projections();
        self.direct_eligible = 0;
        self.scene.clear();
        self.persistent = 0;
        self.fallback = Some("awaiting a new static set");
        self.synced = false;
        self.reused = 0;
        self.captured = 0;
    }

    pub(super) fn sync(&mut self, objects: &[Instance], submitted: usize, supported: bool) {
        // These are the complete static prefix, including off-atlas blockers.
        // A rigid object with unchanged bounds can still rotate in place.
        let fallback = if !supported {
            Some("visibility storage unavailable or static transforms can change in place")
        } else if objects.len() != submitted
            || objects
                .iter()
                .enumerate()
                .any(|(i, m)| m.slot as usize != i || !matches!(m.owner, Owner::Static(_)))
        {
            Some("incomplete static ownership")
        } else if objects.iter().any(|m| matches!(m.owner,
            Owner::Static(key) if self.masks.get(&key) == Some(&false)))
        {
            Some("masked blocker moved without replacement bounds")
        } else if objects.is_empty() {
            Some("no submitted static geometry")
        } else {
            None
        };
        if fallback.is_some() || self.scene != objects {
            self.invalidate();
            if fallback.is_none() {
                self.scene.extend_from_slice(objects);
                self.blockers.extend(objects.iter().copied().filter(|m|
                    matches!(m.owner, Owner::Static(key) if self.masks.contains_key(&key))));
            }
        }
        self.fallback = fallback;
        self.synced = true;
    }

    /// Keep existing physical page numbers when the nearest mesh set changes.
    /// Rebuild every link into the compact dispatch range before publishing it.
    pub(super) fn place(&mut self, meshes: &[Instance], pages: u32, words: &mut [u32]) {
        if self.scene.is_empty() {
            return;
        }
        let heads = (4 + SLOTS + MESHES * 12) as usize;
        let atlas = heads + PAGES as usize;
        let count = pages as usize;
        let mut records: Vec<Projection> = words[atlas..atlas + 8 * count]
            .chunks_exact(8)
            .map(|w| w.try_into().unwrap())
            .collect();
        let mut remap = [0; PAGES as usize + 1];
        let mut occupied = [false; PAGES as usize];
        let mut keys = Vec::with_capacity(count);
        self.retained = 0;
        self.persistent = 0;
        self.masked_pages = 0;
        self.direct_retained = 0;
        self.direct_eligible = 0;
        let reach = f32::from_bits(words[3]);
        for (i, page) in records.iter_mut().enumerate() {
            let owner = &meshes[(page[3] & 0xffff) as usize];
            if !matches!(owner.owner, Owner::Static(_)) {
                keys.push(None);
                continue;
            }
            if !self.blockers.is_empty() {
                // Include unselected sources. A transparent texel can reveal
                // another owner, so checking only the previous hit is unsafe.
                let xyz = |i: usize| Vec3::from_array(std::array::from_fn(|j| f32::from_bits(page[i + j])));
                let center = xyz(0);
                // Capture starts 1 cm outside the face. Pad both ends for
                // floating point rounding and the secondary ray origin.
                let extent = xyz(4) + Vec3::splat(0.02) + center.abs() * (8. * f32::EPSILON);
                let overlaps = |margin: f32| {
                    let e = extent + Vec3::splat(margin);
                    !center.is_finite() || !e.is_finite() || self.blockers.iter().any(|b|
                        b.slot == owner.slot ||
                        (b.min.cmple(center + e).all() && b.max.cmpge(center - e).all()))
                };
                if overlaps(0.) {
                    self.masked_pages += 1;
                    page[3] |= MASKED;
                    keys.push(None);
                    continue;
                }
                if !(reach > 0.) || overlaps(reach) { page[3] |= MASKED_BOUNCE; }
            }
            self.persistent += 1;
            let direct = u32::from(page[3] & MASKED_BOUNCE == 0);
            self.direct_eligible += direct;
            let mut key = *page;
            key[7] = owner.slot;
            key[3] >>= 16;
            keys.push(Some(key));
            if self.filled
                && let Some(&slot) = self.slots.get(&key)
                && slot < pages
                && !occupied[slot as usize]
            {
                remap[i + 1] = slot + 1;
                occupied[slot as usize] = true;
                page[3] |= REUSED;
                self.retained += 1;
                self.direct_retained += direct;
            }
        }
        self.evicted += self.slots.len() as u64 - u64::from(self.retained);
        self.slots.clear();
        let mut free = (0..pages).filter(|&p| !occupied[p as usize]);
        for (key, slot) in keys.into_iter().zip(&mut remap[1..]) {
            if *slot == 0 {
                *slot = free.next().unwrap() + 1;
            }
            if let Some(key) = key {
                self.slots.insert(key, *slot - 1);
            }
        }
        for head in &mut words[heads..atlas] {
            *head = remap[*head as usize];
        }
        for (mut page, &slot) in records.into_iter().zip(&remap[1..]) {
            page[7] = remap[page[7] as usize];
            let start = atlas + 8 * (slot as usize - 1);
            words[start..start + 8].copy_from_slice(&page);
        }
        // Two camera moves without an intervening capture cannot promote
        // a slot that has only been reserved.
        self.filled = false;
    }

    /// 0 always traces, 1 retains marked pages, 2 retains every static page.
    pub(super) fn capture(&mut self, pages: u32) -> u32 {
        self.reused = if self.filled {
            self.persistent
        } else {
            self.retained
        };
        self.direct_history = if self.filled { self.direct_eligible } else { self.direct_retained };
        self.captured = pages - self.reused;
        if self.synced {
            self.retained_after_sync += u64::from(self.reused);
            self.synced = false;
        }
        self.total_reused += u64::from(self.reused);
        self.total_captured += u64::from(self.captured);
        let mode = if self.scene.is_empty() {
            0
        } else if self.filled {
            2
        } else {
            1
        };
        self.filled = mode != 0;
        mode
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Resident, SIDES};
    use super::*;

    fn tile(slot: u32) -> Instance {
        Instance {
            slot,
            custom: slot + 100,
            min: Vec3::X * slot as f32,
            max: Vec3::X * slot as f32 + Vec3::ONE,
            owner: Owner::Static(RtKey::Model(slot)),
        }
    }

    fn sync(state: &mut Resident, objects: &[Instance], eye: Vec3) -> Vec<u32> {
        state.visibility.sync(objects, objects.len(), true);
        state.submitted = objects.len() as u32;
        state.pending = false;
        state.candidates = objects.to_vec();
        state.directory(eye)
    }

    fn face(words: &[u32], slot: u32, side: u32) -> (u32, bool) {
        let heads = 4 + SLOTS + MESHES * 12;
        let owner = words[4 + slot as usize] - 1;
        let physical = words[(heads + owner * SIDES + side) as usize] - 1;
        let record = (heads + PAGES + 8 * physical) as usize;
        let packed = words[record + 3];
        assert_eq!(packed & 255, owner);
        assert_eq!(packed >> 16, side);
        (physical, packed & REUSED != 0)
    }

    #[test]
    fn lumen_surface_cache_first_hit_switch_retraces_without_forgetting_blockers() {
        let mut state = Resident::default();
        let mut meshes = [tile(0), tile(1)];
        meshes[1].min.x = 400.;
        meshes[1].max.x = 401.;
        state.visibility.register_mask(RtKey::Model(1), CardMask::Masked);
        sync(&mut state, &meshes, Vec3::ZERO);
        for _ in 0..2 {
            state.visibility.capture(state.pages);
            state.visibility.capture(state.pages);
            assert_eq!(state.visibility.reused, SIDES);
            let retired = state.visibility.evicted;
            state.visibility.forget_projections();
            let words = state.directory(Vec3::ZERO);
            assert_eq!(state.visibility.evicted, retired + u64::from(SIDES));
            assert!(!face(&words, 0, 0).1);
            assert_eq!(state.visibility.masked_pages, SIDES);
            state.visibility.capture(state.pages);
            assert_eq!(state.visibility.reused, 0);
            assert_eq!(state.visibility.direct_history, 0);
        }
    }

    #[test]
    fn lumen_surface_cache_masks_veto_overlapping_and_unbounded_history() {
        let mut s = Resident::default();
        let mut objects = [tile(0), tile(1), tile(2), tile(3)];
        // 0 touches mask 1, 2 is inside bounce reach only, 3 is isolated.
        for (i, x) in [(2, 8.), (3, 2000.)] {
            objects[i].min.x = x;
            objects[i].max.x = x + 1.;
        }
        let key = RtKey::Model(1);
        s.visibility.register_mask(key, CardMask::Masked);
        let words = sync(&mut s, &objects, Vec3::ZERO);
        let tag = |slot| {
            let at = (4 + SLOTS + MESHES * 12 + PAGES + 8 * face(&words, slot, 0).0) as usize;
            words[at + 3]
        };
        for slot in [0, 1] {
            assert_ne!(tag(slot) & MASKED, 0);
            assert!(!raster_eligible(tag(slot), slot));
        }
        assert_ne!(tag(2) & MASKED_BOUNCE, 0);
        assert!(raster_eligible(tag(2), 2));
        assert!(raster_eligible(tag(3), 3));
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!(s.visibility.capture(s.pages), 2);
        assert_eq!(s.visibility.reused, 2 * SIDES);
        assert_eq!(s.visibility.masked_pages, 2 * SIDES);
        assert_eq!(s.visibility.direct_history, SIDES);
        assert_ne!(s.visibility.indirect_veto(), 0);
        let warm = sync(&mut s, &objects, Vec3::ZERO);
        for slot in 0..4 {
            assert_eq!(face(&warm, slot, 0).1, slot >= 2);
        }
        // A moved cutout can cross a previously distant card. No old
        // primary or indirect visibility is valid without new bounds.
        s.visibility.register_mask(key, CardMask::VertexEdit);
        sync(&mut s, &objects, Vec3::ZERO);
        assert_eq!(s.visibility.capture(s.pages), 0);
        assert_eq!(s.visibility.reused, 0);
        assert_eq!(s.visibility.direct_history, 0);
        assert_ne!(s.visibility.indirect_veto(), 0);
        s.visibility.register_mask(key, CardMask::Opaque);
        sync(&mut s, &objects, Vec3::ZERO);
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!(s.visibility.reused, 0);
        assert_eq!(s.visibility.indirect_veto(), 0);
    }

    #[test]
    fn lumen_surface_cache_accounts_for_an_off_atlas_cutout() {
        let mut s = Resident::default();
        let mut objects: Vec<_> = (0..=MESHES).map(tile).collect();
        // The last two cells touch. Only the nearer one fits on the atlas.
        s.visibility.register_mask(RtKey::Model(MESHES), CardMask::Masked);
        let words = sync(&mut s, &objects, Vec3::ZERO);
        assert_eq!(words[(4 + MESHES) as usize], 0);
        assert_eq!(s.visibility.masked_pages, SIDES);
        s.visibility.capture(s.pages);
        s.visibility.capture(s.pages);
        assert_eq!(s.visibility.reused, PAGES - SIDES);
        objects.pop();
        sync(&mut s, &objects, Vec3::ZERO);
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!(s.visibility.reused, 0);
        assert_eq!(s.visibility.capture(s.pages), 2);
        assert_eq!(s.visibility.reused, PAGES);
    }

    #[test]
    fn lumen_surface_cache_motion_keeps_only_matching_pages_after_build() {
        let mut s = Resident::default();
        let objects: Vec<_> = (0..=MESHES).map(tile).collect();
        let before = sync(&mut s, &objects, Vec3::ZERO);
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!((s.visibility.reused, s.visibility.captured), (0, PAGES));
        assert_eq!(s.visibility.capture(s.pages), 2);
        assert_eq!((s.visibility.reused, s.visibility.captured), (PAGES, 0));

        let far = Vec3::X * 100.;
        assert!(s.camera_changed_selection(far));
        let after = s.directory(far);
        for side in 0..SIDES {
            for slot in 1..MESHES {
                assert_eq!(
                    face(&after, slot, side),
                    (face(&before, slot, side).0, true)
                );
            }
            assert_eq!(
                face(&after, MESHES, side),
                (face(&before, 0, side).0, false)
            );
        }
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!(
            (s.visibility.reused, s.visibility.captured),
            (PAGES - SIDES, SIDES)
        );
        assert_eq!(s.visibility.evicted, SIDES as u64);
        sync(&mut s, &objects, far);
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!(s.visibility.retained_after_sync, PAGES as u64);

        // Two publications without an intervening capture must not turn
        // a newly assigned physical slot into a cache hit.
        sync(&mut s, &objects, Vec3::ZERO);
        sync(&mut s, &objects, Vec3::ZERO);
        s.visibility.capture(s.pages);
        assert_eq!(s.visibility.reused, 0);
    }

    #[test]
    fn lumen_surface_cache_rejects_edit_rebase_occluder_and_rigid_reuse() {
        let mut s = Resident::default();
        let mut objects = [tile(0), tile(1)];
        let capture = |s: &mut Resident, objects: &[Instance]| {
            sync(s, objects, Vec3::ZERO);
            s.visibility.capture(s.pages);
            (s.visibility.reused, s.visibility.captured)
        };
        let all = SIDES * 2;
        assert_eq!(capture(&mut s, &objects), (0, all));
        assert_eq!(capture(&mut s, &objects), (all, 0));
        // The first owner did not change, but the second can occlude it.
        objects[1].min.y += 0.25;
        assert_eq!(capture(&mut s, &objects), (0, all));
        objects[1].owner = Owner::Static(RtKey::Street(7));
        assert_eq!(capture(&mut s, &objects), (0, all));
        objects[1].custom += 1;
        assert_eq!(capture(&mut s, &objects), (0, all));
        // Source edits and frame rebases revoke even bit-identical entries.
        for _ in 0..2 {
            assert_eq!(capture(&mut s, &objects), (all, 0));
            assert!(s.invalidate());
            assert_eq!(capture(&mut s, &objects), (0, all));
        }
        s.visibility.sync(&objects, objects.len() + 1, true);
        assert_eq!(s.visibility.capture(all), 0, "unrepresented occluder");
        objects[1].owner = Owner::Rigid {
            kind: 1,
            model: 1,
            card_actor: None,
            rigid_transform: None,
        };
        assert_eq!(capture(&mut s, &objects), (0, all));
        assert_eq!(capture(&mut s, &objects), (0, all));
        // A stable actor can identify a sample, but cannot validate the next ray.
        for id in [7, 7, 9] {
            objects[1].owner = Owner::Rigid {
                kind: crate::rt_scene::RT_DYN_KIND_VEHICLE,
                model: 1,
                card_actor: Some(crate::agents::CardActor::Vehicle(id)),
                rigid_transform: None,
            };
            assert_eq!(capture(&mut s, &objects), (0, all));
        }
    }
}

#[cfg(test)]
#[test]
fn lumen_surface_cache_gpu_relights_reused_texels_and_retraces_edits() {
    exercise_capture(CaptureCase::Relight);
}

#[cfg(test)]
#[test]
fn lumen_surface_cache_gpu_idle_refits_keep_pages_but_vertex_edits_revoke_them() {
    crate::rt_scene::local::with(true, || {
        crate::rt_scene::moved::with(true, || exercise_capture(CaptureCase::Relight))
    });
}

#[cfg(test)]
#[test]
fn lumen_surface_cache_gpu_tracks_moving_offscreen_lamps() {
    exercise_capture(CaptureCase::Lamps);
}

#[test]
fn lumen_surface_cache_gpu_shares_card_tile_lists_and_falls_back_across_grid_edges() {
    exercise_capture(CaptureCase::Binned);
}

#[test]
fn lumen_surface_cache_gpu_reuses_static_pages_around_moving_vehicles() {
    exercise_capture(CaptureCase::Traffic);
}

#[test]
fn lumen_surface_cache_gpu_queries_each_direct_term_once_per_texel() {
    // Instrument the same two calls the scene makes on every endpoint.
    // Keep an output parameter to catch losing the local specular term.
    let pass = crate::wgsl!("scene_capture.wgsl");
    let calls = &pass
        [pass.find("var<private> lc_sunlight").unwrap()..pass.find("fn lc_lighting(").unwrap()];
    let shader = String::from(
        r#"
struct RtHit { t: f32 }
var<private> sun_count: f32;
var<private> local_count: f32;
fn rt_sun_visible(o: vec3f, d: vec3f, reach: f32) -> f32 {
    sun_count += 1.;
    return .75;
}
fn rt_eval_local_lights(p: vec3f, n: vec3f, h: RtHit, v: vec3f, spec: ptr<function,vec3f>) -> vec4f {
    local_count += 1.;
    *spec = vec3f(.5);
    return vec4f(1.,.25,0.,1.);
}
"#,
    ) + calls
        + r#"
@group(0) @binding(0) var<storage,read_write> result: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let p = vec3f(1.);
    var a: vec3f;
    var b: vec3f;
    let s = lc_sun(0.,p,p,1.);
    let q = lc_local(0.,p,p,RtHit(1.),p,&a);
    let t = lc_sun(1.,p,p,1.);
    let r = lc_local(1.,p,p,RtHit(1.),p,&b);
    result[0] = vec4f(s,t,a.x,b.x);
    result[1] = vec4f(sun_count,local_count,q.y,r.y);
}
"#;
    if let Some(out) = crate::metal_energy_tests::read_grid(shader, 1, 1) {
        assert_eq!(out[0], [0.75, 0.75, 0.5, 0.5, 1., 1., 0.25, 0.25]);
    }
}

#[cfg(test)]
#[test]
fn lumen_surface_cache_gpu_keeps_opaque_pages_and_retraces_edited_cutouts() {
    exercise_capture(CaptureCase::Masked);
}

#[cfg(test)]
#[test]
fn lumen_surface_cache_gpu_recycled_slot_restarts_light_history() {
    exercise_capture(CaptureCase::Recycle);
}

#[cfg(test)]
enum CaptureCase {
    Relight,
    Lamps,
    Binned,
    Traffic,
    Masked,
    Recycle,
}

// Drive the same scene update and card writer as play. Nothing in the test
// injects a change bit, a page assignment or a previous lighting sample.
#[cfg(test)]
fn recycle_slot(
    scene: &crate::rt_scene::RtScene,
    add: impl Fn(RtKey, u32),
    light: impl Fn(&[f32]),
    lit: &[f32],
    capture: impl Fn(u32) -> (Vec<[u32; 16]>, serde_json::Value),
) {
    let first = RtKey::Cell(0, 0);
    let frame = |key: RtKey, reused: bool| {
        let (data, report) = capture(if reused { super::SIDES } else { 0 });
        let source = &report["selected"][0];
        assert_eq!(source["slot"], 0);
        assert_eq!(source["source"]["rt_key"], format!("{key:?}"));
        let hits = &report["counters"]["visibility"];
        assert_eq!(hits["reused_texels"].as_u64().unwrap() > 0, reused);
        let counts = &report["radiosity"]["counts"];
        assert!(counts["rays"].as_u64().unwrap() > 0);
        assert!(counts["integrated"].as_u64().unwrap() > 0);
        assert_eq!(counts["ownership_changed"], !reused);
        if !reused {
            assert_eq!(counts["prior_valid"], false);
            assert_eq!(counts["temporal"]["retained"], 0);
        }
        (data, report)
    };
    let (cold, start) = frame(first, false);
    let (warm, stable) = frame(first, true);
    let counts = &stable["radiosity"]["counts"];
    assert_eq!(counts["prior_valid"], true);
    assert!(counts["temporal"]["retained"].as_u64().unwrap() > 0);
    assert!(warm.iter().zip(&cold).all(|(a, b)| a[..4] == b[..4]));
    assert!(
        warm.iter()
            .any(|t| f32::from_bits(t[0]) > 0. && f32::from_bits(t[12]) > 0.)
    );

    // Change the two light sources separately without touching visibility.
    // Keep the sun above twilight. Terrain is a street receiver whose
    // fallback lamps turn on when Look.sun is left at the horizon.
    let mut dark = lit.to_vec();
    dark[4..7].fill(0.);
    const SUN_Y: usize = 41 * 4 + 1;
    let mut dusk = dark.clone();
    dusk[SUN_Y] = 0.;
    light(&dusk);
    let (lamps, _) = frame(first, true);
    assert!(
        lamps.iter().any(|t| f32::from_bits(t[0]) > 0.),
        "the dusk control must receive fallback lamp light"
    );
    light(lit);
    let (daylight, _) = frame(first, true);
    assert!(daylight.iter().zip(&warm).all(|(a, b)| a[..4] == b[..4]));
    light(&dark);
    let (sky, direct) = frame(first, true);
    let counts = &direct["radiosity"]["counts"];
    assert_eq!(counts["capture_changed"], true);
    assert_eq!(counts["prior_valid"], false);
    assert!(counts["temporal"]["capture_changed"].as_u64().unwrap() > 0);
    assert!(
        sky.iter()
            .all(|t| t[..3].iter().all(|&x| f32::from_bits(x) == 0.))
    );
    assert!(sky.iter().any(|t| f32::from_bits(t[12]) > 0.));
    dark[16..24].fill(0.);
    light(&dark);
    let (black, bounce) = frame(first, true);
    let counts = &bounce["radiosity"]["counts"];
    assert_eq!(counts["ray_source_changed"], true);
    assert_eq!(counts["prior_valid"], false);
    assert!(counts["temporal"]["ray_changed"].as_u64().unwrap() > 0);
    assert!(
        black
            .iter()
            .all(|t| t[12..15].iter().all(|&x| f32::from_bits(x) == 0.))
    );

    // Repopulate both banks. Replace just the geometry, retaining the same
    // key, slot, bounds and projection, then check both banks after the edit.
    light(lit);
    let (restored, _) = frame(first, true);
    assert!(restored.iter().any(|t| f32::from_bits(t[12]) > 0.));
    let (before, _) = frame(first, true);
    add(first, 3);
    assert_eq!(scene.lumen_surface_cache_stats()["ready"], false);
    let (changed, edit) = frame(first, false);
    assert_eq!(edit["lifecycle"]["atlas"], start["lifecycle"]["atlas"]);
    assert_ne!(edit["generation"], start["generation"]);
    assert!(
        before
            .iter()
            .zip(&changed)
            .any(|(a, b)| { f32::from_bits(a[12]) > 0. && f32::from_bits(b[3]) < 0. })
    );
    let (next, stable) = frame(first, true);
    assert_eq!(stable["radiosity"]["counts"]["prior_valid"], true);
    for data in [&changed, &next] {
        for t in data.iter().filter(|t| f32::from_bits(t[3]) < 0.) {
            assert_eq!(t[12..], [0; 4], "uncovered texel retained a bounce");
        }
    }
    scene.invalidate_lumen_surface_cache();
    let (fresh, _) = frame(first, false);
    assert!(
        changed == fresh,
        "recycled lighting differs from a cold capture"
    );

    // A different owner must start cold even with pixel-identical input.
    let second = RtKey::Cell(1, 0);
    scene.remove(first);
    assert_eq!(scene.lumen_surface_cache_stats()["ready"], false);
    add(second, 3);
    let (new, replaced) = frame(second, false);
    assert_eq!(replaced["lifecycle"]["atlas"], start["lifecycle"]["atlas"]);
    assert!(
        new.iter()
            .zip(&fresh)
            .all(|(a, b)| a[..4] == b[..4] && a[12..] == b[12..])
    );
    eprintln!("verified RtScene card relighting and both history banks across slot reuse");
}

#[cfg(test)]
fn exercise_capture(case: CaptureCase) {
    use crate::look::{self, ShaderFeatures};
    use crate::rt_gi::lumen::speed::gpu::waves::read_buffer;
    use crate::rt_scene::{RtGeom, RtKey, RtScene, RtSceneInit};
    use crate::scene::{ObjectKind, Vertex};
    use glam::Vec3;
    use wgpu::BufferUsages as B;
    use wgpu::util::DeviceExt;
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let lamps = matches!(case, CaptureCase::Lamps | CaptureCase::Binned);
    let binned = matches!(case, CaptureCase::Binned);
    let traffic = matches!(case, CaptureCase::Traffic);
    let masked = matches!(case, CaptureCase::Masked);
    let recycle = matches!(case, CaptureCase::Recycle);
    let features = ShaderFeatures {
        rt_gi: true,
        surface_lighting: true,
        dynamic_lighting: lamps,
        trace_authored: masked,
        park_aaa: masked,
        ..ShaderFeatures::NONE
    };
    look::with_shader_features(features, || {
        super::with_lumen_surface_cache(true, || {
            super::radiosity::with_lumen_radiosity(recycle, || {
                assert!(supported());
                let (d, q) = (&ctx.device, &ctx.queue);
                let upload = |contents: &[u8], usage| {
                    d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents,
                        usage,
                    })
                };
                let mut uniform = vec![0f32; look::LOOK_UNIFORM_BYTES / 4];
                uniform[2] = 1.;
                if lamps {
                    uniform[3] = 1.; // trace the sun
                    uniform[20 * 4 + 2] = -1.; // camera looks down -Z
                }
                uniform[4..8].copy_from_slice(&[1., 1.5, 2., 1.]);
                if recycle {
                    // A lit hemisphere gives the unoccluded bounce nonzero energy.
                    uniform[41 * 4 + 1] = 1.; // Look.sun.y, no dusk street lamps
                    uniform[16..19].fill(1.);
                    uniform[20..23].fill(1.);
                }
                let lighting = upload(bytemuck::cast_slice(&uniform), B::UNIFORM | B::COPY_DST);
                let mut vertices = [
                    [-2., -2., -2.],
                    [2., -2., -2.],
                    [0., 2., -2.],
                    [-2., -2., -3.],
                    [2., -2., -3.],
                    [0., 2., -3.],
                ]
                .map(|pos| Vertex {
                    pos,
                    normal: 0x7f0000,
                    color: 0xffffff,
                });
                if recycle {
                    // Keep the projection bounds while uncovering previously lit texels.
                    for v in &mut vertices[3..] {
                        v.pos[0] *= 0.5;
                        v.pos[1] *= 0.5;
                    }
                }
                if masked {
                    for v in &mut vertices[3..] {
                        v.pos[0] += 12.;
                        v.color = 0; // packed UV0 (0, 0)
                    }
                }
                let vb = upload(bytemuck::cast_slice(&vertices), B::STORAGE | B::BLAS_INPUT | B::COPY_DST);
                let ib = upload(
                    bytemuck::cast_slice(&[0u32, 1, 2]),
                    B::STORAGE | B::BLAS_INPUT,
                );
                let mut material = [0f32; 64];
                material[..4].fill(0.8);
                let cutout = crate::authored::GpuMaterial {
                    layer: 0,
                    flags: crate::authored::F_ALPHA_MASK | crate::authored::F_UV0_MAPS,
                    base: [0.8, 0.8, 0.8, 0.5],
                    ..crate::authored::GpuMaterial::vertex_colour()
                };
                let mask = masked.then(|| {
                    material[16..32].copy_from_slice(bytemuck::cast_slice(std::slice::from_ref(&cutout)));
                    let texture = d.create_texture(&wgpu::TextureDescriptor {
                        label: Some("mutable card cutout"),
                        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    });
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2Array),
                        ..Default::default()
                    })
                });
                let mat = upload(bytemuck::cast_slice(&material), B::STORAGE);
                let mut scene = RtScene::new(
                    d,
                    q,
                    RtSceneInit {
                        vertex_buf: &vb,
                        index_buf: &ib,
                        material_buf: &mat,
                        look_buf: &lighting,
                        kit_albedo_view: mask.as_ref(),
                        kit_orm_view: None,
                        kit_normal_view: None,
                        kit_layers: 1,
                    },
                );
                let lamp = |x: f32| {
                    [
                        x,
                        0.,
                        0.75,
                        150.,
                        1.,
                        0.25,
                        0.25,
                        12.,
                        0.,
                        0.,
                        -1.,
                        -1.,
                        0.,
                        f32::from_bits(3),
                        0.,
                        0.,
                    ]
                };
                let mut far = lamp(640.);
                far[2] = 640.;
                let sources = vec![far; if binned { 65 } else { 1 }];
                let lights = upload(bytemuck::cast_slice(&sources), B::STORAGE | B::COPY_DST);
                let count = upload(bytemuck::cast_slice(&[0u32; 4]), B::STORAGE | B::COPY_DST);
                // Exercise the same GPU-built grid as the merged gameplay list.
                let grid = binned
                    .then(|| crate::rt_dynamic_lights::RtDynamicLightsGpu::new(d, &lights, &count));
                if let Some(grid) = &grid {
                    scene.bind_local_lights(&grid.merged_lights, &grid.merged_count, true);
                } else if lamps {
                    scene.bind_local_lights(&lights, &count, true);
                }
                let add = |key, base_vertex| {
                    scene.add(
                        key,
                        vec![RtGeom {
                            base_vertex,
                            first_index: 0,
                            vertex_count: 3,
                            index_count: 3,
                            material: 0,
                            kind: ObjectKind::Terrain as u32,
                        }],
                        // Shift the tile boundary so a single tile has valid
                        // hits in both bins adjacent to X=0.
                        Vec3::new(if binned { -3. } else { -2. }, -2., -3.),
                        Vec3::new(2., 2., -2.),
                    );
                };

                let register = |base_vertex| add(RtKey::Cell(0, 0), base_vertex);
                // In the radiosity case use the last four words of the readback
                // copy for the current indirect bank. Leave the scene untouched.
                let indirect = if recycle {
                    format!(
                        "saved[id.x].face = bitcast<vec4u>(lc.indirect[lc.bank * {}u + id.x]);",
                        PAGES * RES * RES
                    )
                } else {
                    String::new()
                };
                // Read through the actual scene binding so the same test covers
                // the production buffer layout and the visibility reset on edits.
                let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("card readback"),
                    source: wgpu::ShaderSource::Wgsl(
                        (super::capture_source()
                            + r#"
@group(1) @binding(0) var<storage,read_write> saved: array<LcTexel>;
@compute @workgroup_size(64)
fn read_cards(@builtin(global_invocation_id) id: vec3u) {
    saved[id.x] = lc.texels[id.x];
"#
                            + &indirect
                            + "\n}\n")
                        .into(),
                    ),
                });
                let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        ..super::SurfaceCache::layout_entry()
                    }],
                });
                let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&layout)],
                    immediate_size: 0,
                });
                let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some("read_cards"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                // Also dispatch the original two evaluations, after clearing
                // visibility history. Compare every word, including invalid texels.
                let reference = lamps.then(|| {
                    let original = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("card reference"),
                        source: wgpu::ShaderSource::Wgsl(
                            super::capture_source_with_sharing(false).into(),
                        ),
                    });
                    d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: None,
                        layout: Some(&pl),
                        module: &original,
                        entry_point: Some("lc_capture"),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                });
                let texels = super::SIDES * RES * RES;
                let buffer = d.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: u64::from(texels) * super::TEXEL_BYTES,
                    usage: B::COPY_SRC | B::STORAGE,
                    mapped_at_creation: false,
                });
                let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                });
                if let Some(view) = mask.as_ref() {
                    register(0);
                    let mut cells = [(RtKey::Model(1), vec![RtGeom {
                        base_vertex: 3, first_index: 0, vertex_count: 3, index_count: 3,
                        material: 1, kind: ObjectKind::Model as u32,
                    }], Vec3::new(10., -2., -3.), Vec3::new(14., 2., -3.))];
                    scene.register_authored_geometry(&mut cells, &[0, 1, 2], &[crate::authored::GpuMaterial::vertex_colour(), cutout]);
                    for (key, geoms, min, max) in cells { scene.add(key, geoms, min, max); }
                    let counts = d.create_buffer(&wgpu::BufferDescriptor {
                        label: None, size: super::COUNTER_BYTES,
                        usage: B::COPY_SRC | B::COPY_DST, mapped_at_creation: false,
                    });
                    let frame = |alpha: u8, warm: bool| {
                        let t = view.texture();
                        q.write_texture(t.as_image_copy(), &[255, 255, 255, alpha], Default::default(), t.size());
                        let mut enc = d.create_command_encoder(&Default::default());
                        scene.update(&mut enc, Vec3::ZERO);
                        scene.observe_lumen_surface_cache(&mut enc);
                        assert!(scene.lumen_surface_cache_counters(&mut enc, &counts, 0));
                        q.submit([enc.finish()]);
                        let report = scene.lumen_surface_cache_report(Some(&read_buffer(&ctx, &counts)));
                        let pages = &report["lifecycle"]["visibility"];
                        assert_eq!(pages["masked_sources"], 1);
                        assert_eq!(pages["masked_pages"], super::SIDES);
                        assert_eq!(pages["reused_pages"], u32::from(warm) * super::SIDES);
                        let counters = &report["counters"];
                        assert_eq!(counters["visibility"]["reused_texels"], u32::from(warm) * texels);
                        assert_eq!(counters["visibility"]["retraced_texels"], (2 - u32::from(warm)) * texels);
                        counters["valid_texels"].as_u64().unwrap()
                    };
                    let clear = frame(0, false);
                    let covered = frame(255, true);
                    assert!(clear > 0 && covered > clear);
                    assert_eq!(frame(0, true), clear);
                    scene.invalidate_lumen_surface_cache();
                    assert_eq!(frame(255, false), covered);
                    eprintln!("opaque texels={clear}, opaque plus masked texels={covered}, reused={texels}");
                    return;
                }
                if traffic {
                    use crate::rt_scene::{
                        RT_DYN_PART_OPAQUE, RtAgentInstance, RtDynLibrary, RtDynModel,
                    };
                    register(3);
                    scene.set_dyn_tlas_min_gap(1);
                    scene.set_agent_library(RtDynLibrary {
                        models: vec![RtDynModel {
                            model_id: 1,
                            vertices: vertices[..3]
                                .iter()
                                .copied()
                                .map(|mut v| {
                                    v.pos[2] = 0.;
                                    v
                                })
                                .collect(),
                            parts: vec![(vec![0, 1, 2], RT_DYN_PART_OPAQUE)],
                            radius: 3.,
                        }],
                    });
                    let counts = d.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size: super::COUNTER_BYTES,
                        usage: B::COPY_SRC | B::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let frame = |x: Option<f32>, warm: bool| {
                        let eye = Vec3::X * 0.2;
                        let agents = x.map(|x| RtAgentInstance {
                            // Keep one identity while it crosses the receiver and leaves it.
                            card_actor: Some(crate::agents::CardActor::Vehicle(0)),
                            pos: [x, 0., -2.5],
                            rot: [0., 0., 0., 1.],
                            model: 1,
                            scale: 0.75,
                            color: 0xffffff,
                            flags: 0,
                        });
                        scene.sync_agents(eye, agents.as_slice());
                        let mut enc = d.create_command_encoder(&Default::default());
                        scene.update(&mut enc, eye);
                        scene.observe_lumen_surface_cache(&mut enc);
                        assert!(scene.lumen_surface_cache_counters(&mut enc, &counts, 0));
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&pipe);
                            pass.set_bind_group(0, scene.bind_group(), &[]);
                            pass.set_bind_group(1, &bg, &[]);
                            // Slot zero holds the static receiver, with the vehicle after it.
                            pass.dispatch_workgroups(texels / 64, 1, 1);
                        }
                        q.submit([enc.finish()]);
                        let report =
                            scene.lumen_surface_cache_report(Some(&read_buffer(&ctx, &counts)));
                        let pages = &report["lifecycle"]["visibility"];
                        let trace = &report["counters"]["visibility"];
                        let n = u32::from(agents.is_some());
                        let retained = u32::from(warm) * super::SIDES;
                        assert_eq!(pages["moving_instances"], n);
                        assert_eq!(pages["moving_checks"], n == 1);
                        assert_eq!(pages["reused_pages"], retained);
                        assert_eq!(pages["recaptured_pages"], (1 + n) * super::SIDES - retained);
                        assert_eq!(trace["moving_queries"], n * texels);
                        let used = trace["reused_texels"].as_u64().unwrap();
                        let fresh = trace["retraced_texels"].as_u64().unwrap();
                        let overlaps = trace["moving_overlaps"].as_u64().unwrap();
                        assert_eq!(used + fresh, u64::from((1 + n) * texels));
                        assert_eq!(used > 0, warm);
                        assert_eq!(overlaps > 0, x == Some(0.));
                        eprintln!(
                            "card traffic x={x:?} warm={warm} reused={used} traced={fresh} overlaps={overlaps}"
                        );
                        bytemuck::pod_collect_to_vec::<u8, [u32; 16]>(&read_buffer(&ctx, &buffer))
                    };
                    let clear = frame(None, false);
                    assert!(clear.iter().any(|t| f32::from_bits(t[3]) >= 0.));
                    // Include a cold capture while the mover covers the static
                    // owner. Its departure must fill the previously hidden hits.
                    for x in [Some(6.), Some(0.), Some(6.), Some(0.), None] {
                        let now = frame(x, true);
                        assert_eq!(now != clear, x == Some(0.));
                        scene.invalidate_lumen_surface_cache();
                        assert_eq!(now, frame(x, false), "stale card texel at x={x:?}");
                    }
                    return;
                }
                let counter_buffer = || {
                    d.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("card history counters"),
                        size: super::COUNTER_BYTES,
                        usage: B::COPY_SRC | B::COPY_DST,
                        mapped_at_creation: false,
                    })
                };
                let counts = recycle.then(counter_buffer);
                let run = |eye, reused, original: bool| {
                    let mut enc = d.create_command_encoder(&Default::default());
                    scene.update(&mut enc, eye);
                    if let Some(counts) = &counts {
                        scene.observe_lumen_surface_cache(&mut enc);
                        assert!(scene.lumen_surface_cache_counters(&mut enc, counts, 0));
                    } else {
                        scene.refresh_lumen_surface_cache(&mut enc, None);
                    }
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        if original {
                            pass.set_pipeline(reference.as_ref().unwrap());
                            pass.set_bind_group(0, scene.bind_group(), &[]);
                            pass.set_bind_group(1, &bg, &[]);
                            pass.dispatch_workgroups(
                                RES.div_ceil(8),
                                RES.div_ceil(8),
                                super::SIDES,
                            );
                        }
                        pass.set_pipeline(&pipe);
                        pass.set_bind_group(0, scene.bind_group(), &[]);
                        pass.set_bind_group(1, &bg, &[]);
                        pass.dispatch_workgroups(texels / 64, 1, 1);
                    }
                    q.submit([enc.finish()]);
                    let stats = scene.lumen_surface_cache_stats();
                    let counters = &stats["lifecycle"]["visibility"];
                    assert_eq!(counters["reused_pages"], reused);
                    assert_eq!(counters["recaptured_pages"], super::SIDES - reused);
                    bytemuck::pod_collect_to_vec::<u8, [u32; 16]>(&read_buffer(&ctx, &buffer))
                };
                let capture = |eye, reused| run(eye, reused, false);
                register(0);
                if let Some(counts) = &counts {
                    recycle_slot(
                        &scene,
                        add,
                        |light| q.write_buffer(&lighting, 0, bytemuck::cast_slice(light)),
                        &uniform,
                        |pages| {
                            let words = capture(Vec3::ZERO, pages);
                            let report =
                                scene.lumen_surface_cache_report(Some(&read_buffer(&ctx, counts)));
                            (words, report)
                        },
                    );
                    return;
                }
                let cold = capture(Vec3::ZERO, 0);
                let moved = Vec3::X * 0.2;
                assert_eq!(cold, capture(moved, super::SIDES));
                if lamps {
                    let mut previous = cold.clone();
                    let counts = counter_buffer();
                    for (x, n) in [(-1., 1u32), (1., 1), (18., 1), (64., 1), (0., 1), (0., 0)] {
                        q.write_buffer(&lights, 0, bytemuck::cast_slice(&lamp(x)));
                        let n = n * sources.len() as u32;
                        q.write_buffer(&count, 0, bytemuck::bytes_of(&n));
                        if let Some(grid) = &grid {
                            let mut enc = d.create_command_encoder(&Default::default());
                            grid.encode(q, &mut enc, &[], None);
                            q.submit([enc.finish()]);
                        }
                        let now = capture(moved, super::SIDES);
                        // Compare the unobserved frame to the point reference
                        // below so even a diagnostic recovery cannot mask drift.
                        let mut enc = d.create_command_encoder(&Default::default());
                        scene.observe_lumen_surface_cache(&mut enc);
                        assert!(scene.lumen_surface_cache_counters(&mut enc, &counts, 0));
                        q.submit([enc.finish()]);
                        let report =
                            scene.lumen_surface_cache_report(Some(&read_buffer(&ctx, &counts)));
                        let tiles = &report["counters"]["direct_lighting"];
                        eprintln!("lamp x={x} n={n} card tiles={tiles}");
                        let active = binned && n > 0;
                        let total = 4 * super::SIDES;
                        assert_eq!(tiles["binned_tiles"], if active { total } else { 0 });
                        assert_eq!(tiles["unbinned_tiles"], if active { 0 } else { total });
                        assert_eq!(tiles["stale_words"], 0);
                        if active && x.abs() <= 1. {
                            assert!(tiles["shared_word_reads"].as_u64().unwrap() > 0);
                            assert!(tiles["point_word_reads"].as_u64().unwrap() > 0);
                            assert!(tiles["prepared_words"].as_u64().unwrap() > 0);
                        } else if !active || x == 64. {
                            assert_eq!(tiles["prepared_words"], 0);
                            assert_eq!(tiles["shared_word_reads"], 0);
                        }
                        scene.invalidate_lumen_surface_cache();
                        let baseline = run(moved, 0, true);
                        let stale = now
                            .chunks_exact(RES as usize * RES as usize)
                            .zip(baseline.chunks_exact(RES as usize * RES as usize))
                            .filter(|(a, b)| a != b)
                            .count();
                        assert_eq!(stale, 0, "lamp x={x}, count={n}");
                        let increased = now
                            .iter()
                            .zip(&cold)
                            .filter(|(a, b)| f32::from_bits(a[0]) > f32::from_bits(b[0]))
                            .count();
                        eprintln!(
                            "offscreen lamp x={x}, count={n}, {increased} lit texels, {stale} stale pages"
                        );
                        if n == 0 || x > 12. {
                            assert!(now == cold);
                        } else {
                            assert!(increased > 0 && now != previous);
                        }
                        previous = now;
                    }
                    return;
                }
                q.write_buffer(&lighting, 16, bytemuck::bytes_of(&4f32));
                let relit = capture(moved, super::SIDES);
                assert!(
                    cold.iter()
                        .zip(&relit)
                        .any(|(a, b)| f32::from_bits(a[0]) < f32::from_bits(b[0]))
                );
                scene.invalidate_lumen_surface_cache();
                assert_eq!(
                    relit,
                    capture(moved, 0),
                    "new lighting must match a fresh capture"
                );
                register(3);
                assert_eq!(scene.lumen_surface_cache_stats()["ready"], false);
                let changed = capture(moved, 0);
                assert!(
                    changed.iter().zip(&relit).any(|(a, b)| a[3] != b[3]),
                    "edit must change captured depth"
                );
                assert_eq!(changed, capture(moved, super::SIDES));
                if crate::rt_scene::moved::on() {
                    // Same key, geometry span, bounds, page coordinates and
                    // scene mask. Only the positions and the BLAS change.
                    let mut previous = changed;
                    for z in [-2.25, -2.75, -3.] {
                        for v in &mut vertices[3..] {
                            v.pos[2] = z;
                        }
                        let bytes = bytemuck::cast_slice(&vertices[3..]);
                        q.write_buffer(&vb, std::mem::size_of_val(&vertices[..3]) as u64, bytes);
                        scene.vertices_written(3, &vertices[3..]);
                        assert_eq!(scene.lumen_surface_cache_stats()["ready"], false);
                        let now = capture(moved, 0);
                        assert!(now.iter().zip(&previous).any(|(a,b)| a[3] != b[3]));
                        assert_eq!(now, capture(moved, super::SIDES));
                        scene.invalidate_lumen_surface_cache();
                        assert_eq!(now, capture(moved, 0), "stale in-place edit at {z}");
                        previous = now;
                    }
                }
            })
        })
    });
}
