//! (`--canopy-light`, off by default) The crowns the occlusion pass's map
//! round the eye holds (eo-render canopy.rs): every tree
//! prop a props tile draws (the street trees, the parks' `Model::Tree` trees,
//! the lidar broadleaves and the yards' lidar trees), each at its species' size
//! times its own scale (`PropLibrary::tree_dims`: height, half crown) with its
//! crown's base at the species' clearance (eo-props `EzSpecies::clearance_m`,
//! else canopy.rs `CROWN_BASE_SHARE` of its height), on the ground at its foot.
//! The coastal stands are vegetation plants whose crown size the instance does
//! not carry. With `--canopy-shade` the corridor's palms (eo-landmarks palms.rs,
//! drawn as landmarks, not props) are fed once as they are built (`record_palms`),
//! each at its drawn fronds' height, reach and cover; and Golden Gate Park's survey
//! crowns (eo-landmarks park_canopy.rs, drawn as vegetation plants) once as the park
//! places them (`record_park`, park.rs), each at its measured height and ellipse
//! (the radius of the ellipse's area) with its base at canopy.rs
//! `measured_base_share` of its height. The survey's palms are left out: it gives no
//! height for their fronds. The shot record counts the crowns by source.
//!
//! `record` is called as a tile is cooked (props.rs `cook`, on its worker) and
//! keeps the tile's crowns; `pump` (props.rs `PropsRuntime::pump`, each frame)
//! rasters the map on a thread when the eye's snapped origin moved or the
//! crowns changed, and writes the finished raster. Without the switch both
//! return at once: nothing is kept and no map exists.

use eo_props::{Model, Prop};
use eo_render::canopy::{self as cn, Crown};
use glam::Vec3;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};

type Key = (i32, i32);

/// The cooked tiles' crowns.
static CROWNS: Mutex<Option<HashMap<Key, Arc<Vec<Crown>>>>> = Mutex::new(None);
/// The crowns changed since the map's last raster.
static DIRTY: AtomicBool = AtomicBool::new(false);
/// The raster running on its thread: (origin, texels, crowns in it).
type Raster = ([f64; 2], Vec<[f32; 2]>, usize);
static PENDING: Mutex<Option<Receiver<Raster>>> = Mutex::new(None);
/// (`--canopy-shade`) the corridor palms' crowns, kept for the whole run.
static PALMS: Mutex<Vec<Crown>> = Mutex::new(Vec::new());
/// (`--canopy-shade`) Golden Gate Park's survey crowns, kept for the whole run, and the
/// survey's palms left out.
static PARK: Mutex<(Vec<Crown>, usize)> = Mutex::new((Vec::new(), 0));
/// The crowns in the last raster started, by source: cooked tiles' tree props, corridor
/// palms, park survey crowns.
static IN_MAP: Mutex<[usize; 3]> = Mutex::new([0; 3]);
/// A raster has been written to the map.
static WRITTEN: AtomicBool = AtomicBool::new(false);
/// (`--canopy-shade`) the city's buildings (footprint bounds, ring, height), to nest the crowns
/// in the street's own skyline (canopy.rs `Skyline`).
static CITY: OnceLock<Vec<([f32; 4], Vec<[f32; 2]>, f32)>> = OnceLock::new();

/// Tiles whose centre lies further than this from the eye are let go (m): past the map's
/// half diagonal (181 m) and its crowns' reach, with room for the eye to come back.
const KEEP_M: f64 = 600.0;

/// Per street species its crown's base over the ground at scale 1 (m), when it gives one.
fn clearances() -> &'static [Option<f64>] {
    static C: OnceLock<Vec<Option<f64>>> = OnceLock::new();
    C.get_or_init(|| {
        eo_props::eztree::street_tree_species()
            .map(|ids| ids.iter().map(|id| eo_props::eztree::ez_species(id).ok().and_then(|s| s.clearance_m)).collect())
            .unwrap_or_default()
    })
}

/// A tile's crowns from its tree props (`tree_dims` per street species: height, half crown; or
/// `drawn`'s, a tree's own drawn height and half crown where it gives one: `--arbor-fit`'s arbor
/// trees, props.rs `ArborFacts::drawn_dims`, the crown's base then at the species' clearance
/// scaled with the tree's height).
pub fn crowns_of(tree_dims: &[[f32; 2]], drawn: &dyn Fn(&Prop) -> Option<[f32; 2]>, props: &[Prop]) -> Vec<Crown> {
    if tree_dims.is_empty() {
        return vec![];
    }
    let clear = clearances();
    props
        .iter()
        .filter(|p| p.model == Model::Tree)
        .filter_map(|p| {
            let i = eo_props::arbor::untag_variant(p.variant).0 as usize % tree_dims.len();
            let d = tree_dims[i];
            let (h, r, sy) = match drawn(p) {
                Some([h, r]) => (h as f64, r as f64, h as f64 / (d[0] as f64).max(1e-3)),
                None => (d[0] as f64 * p.scale[1] as f64, d[1] as f64 * p.scale[0] as f64, p.scale[1] as f64),
            };
            let base = clear.get(i).copied().flatten().map_or(h * cn::CROWN_BASE_SHARE, |c| c * sy).min(0.8 * h);
            let g = p.pos[1];
            (h > 0.5 && r > 0.2).then_some(Crown { x: p.pos[0], z: p.pos[2], ground_y: g, base_y: g + base, top_y: g + h, radius: r, opacity: None })
        })
        .collect()
}

/// (`--canopy-shade`) Keeps the corridor palms' crowns (eo-landmarks palms.rs `canopy_crowns`):
/// the fronds' median height as the underside, their cover as the crown's opacity.
pub fn record_palms(palms: &[eo_landmarks::palms::PalmCrown]) {
    let crowns: Vec<Crown> = palms_to_crowns(palms);
    let covers: Vec<f64> = crowns.iter().filter_map(|c| c.opacity).collect();
    let mean = covers.iter().sum::<f64>() / covers.len().max(1) as f64;
    eprintln!("canopy-shade: {} corridor palms into the crowns' map (mean frond cover {mean:.2})", crowns.len());
    *PALMS.lock().unwrap() = crowns;
    DIRTY.store(true, Ordering::Relaxed);
}

/// (`--canopy-shade`) The corridor palms in the crowns' map (the shot record).
pub fn palm_count() -> usize {
    PALMS.lock().unwrap().len()
}

/// (`--canopy-shade`) Keeps the city's buildings for the crowns' skyline (models.rs, as the
/// city loads): each footprint's bounds, ring and resolved height.
pub fn record_city(city: &eo_data::City) {
    let _ = CITY.get_or_init(|| {
        let b: Vec<_> = city
            .buildings
            .iter()
            .filter(|b| b.ring.len() >= 3 && b.height > 0.0)
            .map(|b| {
                let mut bb = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                for p in &b.ring {
                    bb = [bb[0].min(p[0]), bb[1].min(p[1]), bb[2].max(p[0]), bb[3].max(p[1])];
                }
                (bb, b.ring.clone(), b.height)
            })
            .collect();
        eprintln!("canopy-shade: {} building footprints for the crowns' skyline", b.len());
        b
    });
}

/// The buildings' skyline round the map made at `origin`, or None without the city.
pub fn skyline_for(origin: [f64; 2]) -> Option<cn::Skyline> {
    let city = CITY.get()?;
    let mut sk = cn::Skyline::for_map(origin);
    let w = sk.bounds();
    for (bb, ring, h) in city {
        if (bb[2] as f64) < w[0] || (bb[0] as f64) > w[2] || (bb[3] as f64) < w[1] || (bb[1] as f64) > w[3] {
            continue;
        }
        sk.add_ring(ring, *h);
    }
    Some(sk)
}

/// (`--canopy-shade`) Keeps Golden Gate Park's survey crowns as the park places them
/// (park.rs): every crown but the survey's palms (`park_crowns`).
pub fn record_park(placed: &[eo_landmarks::park_canopy::PlacedCrown]) {
    let (crowns, palms) = park_crowns(placed);
    eprintln!(
        "canopy-shade: {} park survey crowns into the crowns' map ({palms} survey palms left out: no fronds' height; base at {:.3} of height)",
        crowns.len(),
        cn::measured_base_share()
    );
    *PARK.lock().unwrap() = (crowns, palms);
    DIRTY.store(true, Ordering::Relaxed);
}

/// (`--canopy-shade`) The park survey's crowns kept, and its palms left out (the shot record).
pub fn park_count() -> [usize; 2] {
    let g = PARK.lock().unwrap();
    [g.0.len(), g.1]
}

/// The crowns in the map's last raster started, by source: tree props, corridor palms,
/// park survey (the shot record's coverage counter; a settled shot's raster is written).
pub fn in_map() -> [usize; 3] {
    *IN_MAP.lock().unwrap()
}

/// The park survey's placed crowns as the map's (its palms counted, not kept): the trunk
/// on the drawn ground, the measured height (the form's height scale times its species'
/// drawn height), the radius of the measured ellipse's area, the base at
/// `measured_base_share` of the height.
pub fn park_crowns(placed: &[eo_landmarks::park_canopy::PlacedCrown]) -> (Vec<Crown>, usize) {
    let share = cn::measured_base_share();
    let mut palms = 0;
    let crowns = placed
        .iter()
        .filter_map(|p| {
            if p.palm_scale.is_some() {
                palms += 1;
                return None;
            }
            let h = f64::from(p.form.height) * f64::from(eo_landmarks::vegetation::FAR_TREE_SIZE[p.form.species as usize].0);
            let [a, b] = p.radii();
            let r = (f64::from(a) * f64::from(b)).sqrt();
            let g = p.stem.y;
            (h > 0.5 && r > 0.2).then_some(Crown { x: p.stem.x, z: p.stem.z, ground_y: g, base_y: g + share * h, top_y: g + h, radius: r, opacity: None })
        })
        .collect();
    (crowns, palms)
}

fn palms_to_crowns(palms: &[eo_landmarks::palms::PalmCrown]) -> Vec<Crown> {
    palms
        .iter()
        .filter(|p| p.radius > 0.2 && p.base_y > p.ground_y + 0.5)
        .map(|p| Crown { x: p.x, z: p.z, ground_y: p.ground_y, base_y: p.base_y, top_y: p.top_y, radius: p.radius, opacity: Some(p.cover.clamp(0.0, 1.0)) })
        .collect()
}

/// Keeps a cooked tile's crowns (nothing without the switch).
pub fn record(key: Key, tree_dims: &[[f32; 2]], drawn: &dyn Fn(&Prop) -> Option<[f32; 2]>, props: &[Prop]) {
    if !cn::compiled() {
        return;
    }
    let crowns = crowns_of(tree_dims, drawn, props);
    let mut g = CROWNS.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if crowns.is_empty() && !m.contains_key(&key) {
        return;
    }
    m.insert(key, Arc::new(crowns));
    DIRTY.store(true, Ordering::Relaxed);
}

/// Each frame: writes a finished raster, and starts one when the eye's snapped origin
/// moved or the crowns changed (one at a time; the old map stays bound meanwhile).
pub fn pump(ctx: &eo_render::GpuContext, look: &eo_render::look::LookGpu, eye: Vec3) {
    let Some(map) = look.canopy() else { return };
    let mut pending = PENDING.lock().unwrap();
    if let Some(rx) = pending.as_ref() {
        match rx.try_recv() {
            Ok((origin, texels, n)) => {
                map.write(&ctx.queue, origin, &texels);
                WRITTEN.store(true, Ordering::Relaxed);
                eprintln!("canopy-light: {n} crowns in the {} m map at ({:.0}, {:.0})", cn::N as f64 * cn::TEXEL_M, origin[0], origin[1]);
                *pending = None;
            }
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => *pending = None,
        }
    }
    let origin = cn::origin_for([eye.x as f64, eye.z as f64]);
    if map.origin() == Some(origin) && !DIRTY.load(Ordering::Relaxed) {
        return;
    }
    DIRTY.store(false, Ordering::Relaxed);
    let crowns: Vec<Crown> = {
        let mut g = CROWNS.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        let t = eo_street::STREET_TILE_M;
        m.retain(|k, _| ((k.0 as f64 + 0.5) * t - eye.x as f64).hypot((k.1 as f64 + 0.5) * t - eye.z as f64) < KEEP_M);
        let palms = PALMS.lock().unwrap();
        let park = PARK.lock().unwrap();
        let near = |c: &&Crown| cn::reaches(c, origin);
        let props: Vec<Crown> = m.values().flat_map(|v| v.iter()).filter(near).copied().collect();
        let (np, nm) = (props.len(), palms.iter().filter(near).count());
        let crowns: Vec<Crown> = props.into_iter().chain(palms.iter().filter(near).copied()).chain(park.0.iter().filter(near).copied()).collect();
        *IN_MAP.lock().unwrap() = [np, nm, crowns.len() - np - nm];
        crowns
    };
    let (tx, rx) = std::sync::mpsc::channel();
    *pending = Some(rx);
    std::thread::spawn(move || {
        let n = crowns.len();
        // (`--canopy-shade`) the crowns nested in the buildings' skyline round the map
        let skyline = if cn::measured() { skyline_for(origin) } else { None };
        let _ = tx.send((origin, cn::raster_in(&crowns, origin, skyline.as_ref()), n));
    });
}

/// Whether the map holds the cooked tiles' crowns (props.rs `PropsRuntime::settled`, so a
/// capture waits for it): a raster written, none running and none owed. True without the switch.
pub fn settled() -> bool {
    !cn::compiled() || (WRITTEN.load(Ordering::Relaxed) && PENDING.lock().unwrap().is_none() && !DIRTY.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_props::Live;

    #[test]
    fn a_tree_prop_gives_its_species_crown_at_its_scale() {
        let dims = [[9.0f32, 3.0], [12.0, 4.0]];
        let tree = |variant: u16, s: f32| Prop { model: Model::Tree, pos: [10.0, 5.0, -3.0], yaw: 0.0, scale: [s, s, s], variant, live: Live::None };
        let lamp = Prop { model: Model::LampCobra, ..tree(0, 1.0) };
        let c = crowns_of(&dims, &|_| None, &[tree(1, 1.5), lamp]);
        assert_eq!(c.len(), 1, "only the tree");
        let c = c[0];
        assert_eq!((c.x, c.z, c.ground_y), (10.0, -3.0, 5.0));
        assert!((c.top_y - (5.0 + 18.0)).abs() < 1e-9 && (c.radius - 6.0).abs() < 1e-9);
        assert!(c.base_y > c.ground_y && c.base_y <= c.ground_y + 0.8 * 18.0 + 1e-9);
        assert!(crowns_of(&[], &|_| None, &[tree(0, 1.0)]).is_empty(), "no species, no crown");
        // (`--arbor-fit`) a tree's own drawn size where given, its base scaled with its height
        let own = crowns_of(&dims, &|p| (p.variant == 1).then_some([15.0, 5.0]), &[tree(1, 1.5)]);
        assert!((own[0].top_y - (5.0 + 15.0)).abs() < 1e-9 && (own[0].radius - 5.0).abs() < 1e-9, "{:?}", own[0]);
        assert!(own[0].base_y > own[0].ground_y && own[0].base_y <= own[0].ground_y + 0.8 * 15.0 + 1e-9);
    }

    /// Golden Gate Park's survey crowns as the map's: every survey crown but its palms, at its
    /// measured height and ellipse area, its base at the measured trees' share.
    #[test]
    fn the_park_survey_crowns_keep_their_measured_size() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let survey = eo_landmarks::park_canopy::Crown::load(&root).unwrap();
        let placed: Vec<_> = survey.iter().map(|c| c.place(20.0)).collect();
        let (crowns, palms) = park_crowns(&placed);
        assert_eq!(crowns.len() + palms, survey.len(), "every crown kept or counted");
        assert!(crowns.len() > 1000 && palms < survey.len() / 10, "{} crowns, {palms} palms", crowns.len());
        let share = cn::measured_base_share();
        assert!((0.15..0.22).contains(&share), "Takacs Table 1: {share}");
        let mut k = 0;
        for (c, p) in survey.iter().zip(&placed) {
            if p.palm_scale.is_some() {
                continue;
            }
            let m = crowns[k];
            k += 1;
            assert_eq!((m.x, m.z, m.ground_y), (c.x, c.z, 20.0));
            assert!((m.top_y - 20.0 - f64::from(c.height)).abs() < 1e-3, "height");
            assert!((m.radius - (f64::from(c.major) * f64::from(c.minor)).sqrt()).abs() < 1e-3, "ellipse area");
            assert!((m.base_y - 20.0 - share * f64::from(c.height)).abs() < 1e-3, "base");
        }
    }

    /// (`--canopy-shade`, its proof in the park) The densest survey grove's ground, in the sun's
    /// shadow, takes the light the plan's table measures under a closed forest canopy (0.6-5 %
    /// of the open ground's) at a clear sky's diffuse share of 0.10-0.25; the map's census is
    /// printed. The single street tree's proof (Takacs et al. 2016) is canopy.rs's.
    #[test]
    fn the_parks_densest_grove_shades_the_ground_as_a_closed_canopy() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let survey = eo_landmarks::park_canopy::Crown::load(&root).unwrap();
        let placed: Vec<_> = survey.iter().map(|c| c.place(0.0)).collect();
        let (crowns, _) = park_crowns(&placed);
        // the map round the crown with most neighbours inside 20 m
        let dense = crowns.iter().max_by_key(|a| crowns.iter().filter(|b| (a.x - b.x).hypot(a.z - b.z) < 20.0).count()).unwrap();
        let origin = cn::origin_for([dense.x, dense.z]);
        let near: Vec<_> = crowns.iter().filter(|c| cn::reaches(c, origin)).copied().collect();
        let map = cn::raster_of(&near, origin, true);
        let hidden: Vec<f64> = map.iter().map(|t| f64::from(t[0])).collect();
        let share = |lo: f64| hidden.iter().filter(|&&h| h > lo).count() as f64 / hidden.len() as f64;
        let top = hidden.iter().copied().fold(0.0, f64::max);
        let beam = 0.5 * (cn::BEAM_TRANSMISSIVITY_IN_LEAF[0] + cn::BEAM_TRANSMISSIVITY_IN_LEAF[1]);
        let [lo, hi] = cn::CLOSED_CANOPY_TRANSMISSIVITY;
        eprintln!(
            "park grove map at ({:.0}, {:.0}): {} crowns; texels hiding over 0.1, 0.5, 0.9 of the sky: {:.3}, {:.3}, {:.3}; most hidden {top:.3}",
            origin[0], origin[1], near.len(), share(0.1), share(0.5), share(0.9)
        );
        for fd in [0.10, 0.25] {
            let g = (1.0 - fd) * beam + fd * (1.0 - top);
            eprintln!("diffuse share {fd}: the grove's ground takes {g:.4} of the open ground's (closed canopy {lo}-{hi})");
            assert!((lo..=hi).contains(&g), "{g:.4} at {fd}");
        }
        assert!(share(0.5) > 0.05, "a grove, not a lone tree");
    }
}
