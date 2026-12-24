//! Where the ground plants stand: per street ribbon (`Entry`), from the props
//! already placed on it (its trees and their basins), the drawn street and
//! buildings, the DataSF tree list's site field and the pavement condition.
//! Pure and deterministic: the same ribbon always plants the same plants.
//!
//! Distances from the street's own lines (the kerb face, the curb's back, the
//! property line, the zones a planting strip may take) are read from the
//! street-standards table through `Standards`; what grows where (each basin's
//! mix, the strips' plant schemes, the weeds' spacing along a joint) is
//! INFERRED from the approved reference photographs (cards veg-kerb-weeds,
//! veg-front-gardens, veg-ivy-walls) and marked so where it is set.

use super::rng::{hash_pos, unit};
use super::species::{Species, index, table};
use super::{AREAS, BASIN, CAUSED, CRACK, GroundPlant, IVY, KERB, Site, cell_of, jitter, on, urban_flora};
use crate::roadway::Ring;
use crate::{Model, Prop, PropsWorld, basins, project, station_at};
use eo_street::plan::Entry;
use std::collections::HashSet;
use std::sync::OnceLock;

/// A basin plant keeps this far from the trunk's axis (m): the root flare the
/// basin's shader draws round it (props_draw.wgsl `pr_basin`, its flare's reach).
pub const TRUNK_CLEAR_M: f64 = 0.22;
/// A planted strip's length along the kerb (m): INFERRED, from a single basin's
/// length to about a tree spacing.
pub const STRIP_LEN_M: [f64; 2] = [2.4, 5.5];
/// The weeds' mean spacing along a joint at new pavement (m; INFERRED): the
/// gutter's, the curb's back joint's and the wall's foot's.
pub const GAP_GUTTER_M: f64 = 3.0;
pub const GAP_KERB_M: f64 = 4.5;
pub const GAP_WALL_M: f64 = 2.5;
/// The share of facade runs with ivy on them (INFERRED; ivy walls are common in
/// the hill neighbourhoods' photographs, rare downtown).
pub const IVY_SHARE: f32 = 0.09;
/// A facade is looked for this far either side of the property line (m): the
/// drawn footprints stand a little in front of or behind the plan's line.
pub const FACADE_REACH_M: [f64; 2] = [0.5, 1.6];

/// The tree list's records (eo-data `tree_sizes`, with their site), read once a process
/// (`tree_survey::shared_records`, which `--inventory-trees` reads too).
fn tree_sites() -> Option<&'static eo_data::tree_sizes::TreeSizes> {
    static SAID: OnceLock<()> = OnceLock::new();
    crate::tree_survey::shared_records().map_err(|e| SAID.get_or_init(|| eprintln!("ground plants: sf-tree-sizes not read ({e}); no kerb plantings"))).ok()
}

/// The pavement condition table (eo-data `pavement`), read once.
fn pavement() -> Option<&'static eo_data::pavement::Pavement> {
    static P: OnceLock<Option<eo_data::pavement::Pavement>> = OnceLock::new();
    P.get_or_init(|| eo_data::DataPaths::discover().and_then(|p| eo_data::pavement::Pavement::load(&p)).map_err(|e| eprintln!("ground plants: sf-pavement not read ({e:#}); weeds at the new-pavement density")).ok()).as_ref()
}

/// Which planted strip a street tree stands in, from its list record's site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strip {
    Curb,
    Property,
}

/// The site of the list record nearest a placed tree (drawn plan) within 1.5 m:
/// `Sidewalk: Curb side : Yard` and `Sidewalk: Property side : Yard` are planted strips.
pub fn strip_of(x: f64, z: f64) -> Option<Strip> {
    let t = tree_sites()?;
    let s = eo_data::groundscale::scale();
    let k = t.nearest(x / s, z / s, 1.5 / s)?;
    let site = t.sites.get(t.trees[k].site? as usize)?;
    match site.as_str() {
        "Sidewalk: Curb side : Yard" => Some(Strip::Curb),
        "Sidewalk: Property side : Yard" => Some(Strip::Property),
        _ => None,
    }
}

/// The density factor of the weeds by the street's Pavement Condition Index:
/// 0.6 at a new surface (PCI 100), rising to 2.4 at a failed one (INFERRED:
/// broken pavement holds the soil and water weeds root in).
pub fn pci_density(pci: Option<u8>) -> f64 {
    let p = pci.map_or(70.0, |p| p as f64) / 100.0;
    0.6 + 1.8 * (1.0 - p).powf(1.5)
}

/// Whether (x, z) is on the same surface as the walk's point at station `s` and
/// lateral `u_ref` (signed): within the curb face's height of it, so a strip or a
/// joint never spills over a retaining wall onto another level of the street.
fn same_level(w: &PropsWorld, e: &Entry, s: f64, u_ref: f64, x: f64, z: f64) -> bool {
    let (rx, rz, _) = at(e, s, u_ref);
    (w.ground(x, z) - w.ground(rx, rz)).abs() <= w.street.o.curb_face_height
}

/// A frame point `u` across from the ribbon's centreline (+n side positive) at station `s`.
fn at(e: &Entry, s: f64, u: f64) -> (f64, f64, eo_street::plan::Frame) {
    let f = station_at(e, s, false);
    (f.x + f.nx * u, f.z + f.nz * u, f)
}

/// Clamped ground slope at (x, z) for `verge_tufts`' seam and field tufts (the kerb beds
/// use their strip-planar grade instead).
pub(super) fn grad_at(w: &PropsWorld, x: f64, z: f64) -> [f32; 2] {
    let d = 0.3;
    let gx = ((w.ground(x + d, z) - w.ground(x - d, z)) / (2.0 * d)) as f32;
    let gz = ((w.ground(x, z + d) - w.ground(x, z - d)) / (2.0 * d)) as f32;
    // Clamp vertical curb/retaining-wall discontinuities so slope shear cannot
    // stretch a small ground plant into a tall polygon spike.
    let mag = gx.hypot(gz);
    if mag > 0.50 {
        let s = 0.50 / mag;
        [gx * s, gz * s]
    } else {
        [gx, gz]
    }
}

/// Longitudinal street-tangent grade for curb/gutter/walk-joint crack plants:
/// samples strictly along `(tx, tz)` so the 15 cm vertical curb step never
/// enters the slope shear and stretches moss/weeds into spikes.
pub(super) fn crack_grad_at(w: &PropsWorld, x: f64, z: f64, tx: f64, tz: f64) -> [f32; 2] {
    let d = 0.35;
    let slope = ((w.ground(x + tx * d, z + tz * d) - w.ground(x - tx * d, z - tz * d)) / (2.0 * d)).clamp(-0.45, 0.45);
    [(slope * tx) as f32, (slope * tz) as f32]
}

/// Reuse exactly the rings registered by eo_net::game::set_subway, in
/// game metres. Keep them with the world, like its per-ribbon plant cache.
pub(crate) fn street_openings() -> Vec<Ring> {
    if !eo_landmarks::features::subway() {
        return Vec::new();
    }
    eo_street::ground_openings().into_iter().filter(|r| r.len() >= 3).enumerate().map(|(id, r)| Ring::new(r, id as u32)).collect()
}

struct Out<'a> {
    plants: &'a mut Vec<GroundPlant>,
    taken: HashSet<(u16, i64, i64)>,
    openings: &'a [Ring],
}

impl Out<'_> {
    fn push(&mut self, plant: GroundPlant) {
        if !self.openings.is_empty() {
            // Keep leaves growing from beside a well off its steps, too.
            let sp = &table()[plant.species as usize];
            let reach = 0.5 * sp.spread_m[1] * plant.scale[0].max(plant.scale[2]) + sp.height_m[1] * plant.scale[1] * plant.lean.abs();
            if self.openings.iter().any(|r| r.touches(plant.pos[0], plant.pos[2], f64::from(reach))) {
                // A rejected root must not reserve a cell straddling the lip.
                let cell = cell_of(sp, plant.pos[0], plant.pos[2]);
                self.taken.remove(&(plant.species, cell.0, cell.1));
                return;
            }
        }
        self.plants.push(plant);
    }

    /// Plant `id` at (x, y, z) unless its lattice cell already holds one of its kind.
    #[allow(clippy::too_many_arguments)]
    fn put(&mut self, id: usize, site: Site, x: f64, y: f64, z: f64, grad: [f32; 2], yaw: Option<f32>, scale: f32, stretch: f32) {
        self.put_hv(id, site, x, y, z, grad, yaw, scale, scale, stretch);
    }

    #[allow(clippy::too_many_arguments)]
    fn put_hv(&mut self, id: usize, site: Site, x: f64, y: f64, z: f64, grad: [f32; 2], yaw: Option<f32>, scale_xz: f32, scale_y: f32, stretch: f32) {
        self.put_tinted(id, site, x, y, z, grad, yaw, scale_xz, scale_y, stretch, [1.0; 3]);
    }

    #[allow(clippy::too_many_arguments)]
    fn put_tinted(
        &mut self,
        id: usize,
        site: Site,
        x: f64,
        y: f64,
        z: f64,
        grad: [f32; 2],
        yaw: Option<f32>,
        scale_xz: f32,
        scale_y: f32,
        stretch: f32,
        tint_mul: [f32; 3],
    ) {
        // Reuse the existing soil candidates. Fescue tolerates partial
        // shade under street trees. Oatgrass occupies patches on open verges.
        let native = super::native_grass() && table()[id].id == "poa";
        let id = if native {
            let open = site == Site::Crack && verge_clump(x, z, 4.0) > 0.50;
            index(if open { "california-oatgrass" } else { "red-fescue" }).unwrap()
        } else {
            id
        };
        let sp = &table()[id];
        let c = cell_of(sp, x, z);
        if !self.taken.insert((id as u16, c.0, c.1)) {
            return;
        }
        let (seed, jyaw, s, lean, tint) = jitter(sp, x, z);
        // The bluegrass scale includes compensation for its tiny shoots.
        // Keep native blades within the spread used for soil clearance.
        let scale = if native {
            let size = if site == Site::Crack { 1.0 } else { 0.65 };
            s.map(|v| (v * scale_xz.min(1.0)).min(1.0) * size)
        } else {
            [s[0] * scale_xz, s[1] * scale_y, s[2] * scale_xz * stretch]
        };
        self.push(GroundPlant {
            species: id as u16,
            site,
            pos: [x, y, z],
            yaw: yaw.unwrap_or(jyaw),
            scale,
            lean,
            tint: [tint[0] * tint_mul[0], tint[1] * tint_mul[1], tint[2] * tint_mul[2]],
            grad,
            seed,
        });
    }
}

/// The species the parts plant for switch bits `bits` (the library cooks only these).
pub fn species_used(bits: u32) -> Vec<usize> {
    let mut names: Vec<&str> = vec![];
    if bits & BASIN != 0 {
        names.extend(["oxalis", "poa", "litter", "dandelion", "plantain", "bed", "agapanthus", "rosemary"]);
        if eo_landmarks::ground_cover::corridor_grass() {
            names.push("alyssum");
        }
    }
    if bits & KERB != 0 {
        names.extend(["agapanthus", "lavender", "rosemary", "ceanothus", "salvia", "valerian", "aeonium", "alyssum", "bed", "litter", "poa", "dandelion"]);
    }
    if bits & CRACK != 0 {
        names.extend(["moss", "poa", "dandelion", "sowthistle", "alyssum", "plantain", "valerian", "agapanthus"]);
        if eo_landmarks::ground_cover::corridor_grass() {
            names.push("litter");
        }
    }
    if bits & IVY != 0 {
        names.push("ivy");
    }
    if bits & CAUSED != 0 {
        names.extend(urban_flora::all_species());
    }
    if bits & AREAS != 0 {
        // (an area may ask for any plant that stands on the ground)
        names.extend(table().iter().filter(|s| s.form != super::Form::Vine).map(|s| s.id.as_str()));
    }
    if super::native_grass() && bits & (BASIN | KERB | CRACK) != 0 {
        names.push("red-fescue");
        if bits & CRACK != 0 {
            names.push("california-oatgrass");
        }
    }
    let mut ids: Vec<usize> = names.iter().filter_map(|n| index(n)).collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Pick from weighted species ids by `u` in [0, 1).
fn pick(weights: &[(usize, f64)], u: f64) -> usize {
    let total: f64 = weights.iter().map(|w| w.1).sum();
    let mut a = u * total;
    for &(id, wt) in weights {
        if a < wt {
            return id;
        }
        a -= wt;
    }
    weights.last().map_or(0, |w| w.0)
}

fn ids(names: &[(&str, f64)]) -> Vec<(usize, f64)> {
    names.iter().filter_map(|(n, w)| index(n).map(|i| (i, *w))).collect()
}

/// The ground plants of ribbon `e` (index `ei`), given the props its walk placed
/// (`props`: its trees, palms and basins), for the switches that are on.
pub fn plan_entry(w: &PropsWorld, e: &Entry, props: &[Prop], out: &mut Vec<GroundPlant>) {
    let start_len = out.len();
    let mut o = Out { plants: out, taken: HashSet::new(), openings: &w.ground_openings };
    let o = &mut o;
    // the trees that stand in a planted strip (their basins are the strip's).
    let mut strips: Vec<(usize, Strip)> = vec![];
    if on(KERB) {
        for (i, t) in props.iter().enumerate() {
            if matches!(t.model, Model::Tree | Model::Palm) {
                if let Some(s) = strip_of(t.pos[0], t.pos[2]) {
                    strips.push((i, s));
                }
            }
        }
    }
    let basins: Vec<&Prop> = props.iter().filter(|p| p.model == Model::TreeBasin).collect();
    if on(KERB) {
        for &(i, kind) in &strips {
            kerb_strip(w, e, &props[i], kind, &basins, o);
        }
    }
    if on(BASIN) {
        for b in &basins {
            // a strip tree's basin is planted with its strip.
            let strip = strips.iter().any(|&(i, _)| (props[i].pos[0] - b.pos[0]).hypot(props[i].pos[2] - b.pos[2]) < 1.5);
            if !strip {
                basin(b, o);
            }
        }
    }
    if on(CRACK) {
        // (`--caused-weeds` takes the random joint weeds' place.)
        if !on(CAUSED) {
            cracks(w, e, &basins, o);
        }
        verge_tufts(w, e, props, &basins, o);
    }
    if on(CAUSED) {
        caused(w, e, &basins, o);
    }
    if on(IVY) {
        ivy(w, e, o);
    }
    // Keep legacy sidewalk crack weeds and verge tufts strictly off solved switchback stairways
    // and brick carriageways (O(1) early-out whenever switchbacks are inactive).
    if w.street.switchbacks_active() && out.len() > start_len {
        let mut idx = start_len;
        while idx < out.len() {
            let p = out[idx].pos;
            if w.street.streetscape_in_stairway_at(p[0], p[2], 0.35)
                || w.street.streetscape_in_switchback_roadway_at(p[0], p[2], 0.25)
            {
                out.swap_remove(idx);
            } else {
                idx += 1;
            }
        }
    }
}

/// A basin's local frame: its centre, its across (local X) and along-the-kerb (local Z) directions.
fn basin_frame(b: &Prop) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let (s, c) = b.yaw.sin_cos();
    ([b.pos[0], b.pos[2]], [c, -s], [s, c])
}

fn in_basin(b: &Prop, x: f64, z: f64, pad: f64) -> bool {
    let (c, ax, az) = basin_frame(b);
    let (dx, dz) = (x - c[0], z - c[1]);
    let (u, v) = (dx * ax[0] + dz * ax[1], dx * az[0] + dz * az[1]);
    u.abs() <= 0.5 * b.scale[0] as f64 + pad && v.abs() <= 0.5 * b.scale[2] as f64 + pad
}

/// One basin's plants: a 3D textured redwood bark-mulch collar (`Form::Bed`)
/// matching the cutout footprint (plus stray rim leaves & bark crumbs) topped
/// with a place-hashed mix (mulch/litter/grass wisps, Oxalis carpet, or weedy
/// rosettes) and 2-3 subtle low coastal edge-tuft accents tucked cleanly inside
/// the cutout corners, clear of the trunk and sidewalk throughway.
fn basin(b: &Prop, o: &mut Out) {
    let (c, ax, az) = basin_frame(b);
    let slope = basins::slope_of(b.variant);
    let trunk = basins::trunk_of(b.variant);
    let (across, along) = (b.scale[0] as f64, b.scale[2] as f64);
    let grad = [(slope * az[0]) as f32, (slope * az[1]) as f32];
    // Textured 3D redwood bark-mulch collar seated cleanly over the flat `Model::TreeBasin`
    // panel (`+8.4 mm` rim clearance, `-16.6 mm` tucked skirt, stray edge leaves on concrete).
    if let Some(bed) = index("bed") {
        let sp = &table()[bed];
        let cell = cell_of(sp, c[0], c[1]);
        if o.taken.insert((bed as u16, cell.0, cell.1)) {
            let (seed, _, _, _, tint) = jitter(sp, c[0], c[1]);
            o.push(GroundPlant {
                species: bed as u16,
                site: Site::Basin,
                pos: [c[0], b.pos[1] - 0.001, c[1]],
                yaw: b.yaw as f32,
                scale: [across as f32, 0.78, along as f32],
                lean: 0.0,
                tint,
                grad,
                seed,
            });
        }
    }
    let corridor_basin = eo_landmarks::ground_cover::corridor_grass() && eo_landmarks::ground_cover::in_corridor_basin_zone(c[0], c[1]);
    let h = unit(hash_pos(c[0], c[1], 0xba51));
    let mix: Vec<(usize, f64)> = if corridor_basin {
        if h < 0.25 {
            ids(&[("litter", 0.32), ("poa", 0.28), ("oxalis", 0.22), ("alyssum", 0.10), ("dandelion", 0.08)])
        } else if h < 0.72 {
            ids(&[("oxalis", 0.50), ("poa", 0.20), ("alyssum", 0.12), ("litter", 0.10), ("dandelion", 0.08)])
        } else {
            ids(&[("poa", 0.34), ("dandelion", 0.16), ("plantain", 0.16), ("oxalis", 0.14), ("alyssum", 0.08), ("litter", 0.12)])
        }
    } else if h < 0.16 {
        ids(&[("litter", 0.55), ("poa", 0.30), ("oxalis", 0.15)])
    } else if h < 0.66 {
        ids(&[("oxalis", 0.8), ("poa", 0.1), ("litter", 0.05), ("dandelion", 0.05)])
    } else if h < 0.88 {
        ids(&[("poa", 0.45), ("dandelion", 0.15), ("plantain", 0.14), ("oxalis", 0.16), ("litter", 0.1)])
    } else {
        ids(&[("poa", 0.3), ("dandelion", 0.2), ("plantain", 0.2), ("litter", 0.3)])
    };
    let (pitch, keep) = if corridor_basin {
        if h < 0.25 { (0.22, 0.86) } else if h < 0.72 { (0.20, 0.94) } else { (0.18, 0.92) }
    } else if h < 0.16 {
        (0.28, 0.72)
    } else if h < 0.66 {
        (0.24, 0.92)
    } else if h < 0.88 {
        (0.19, 0.9)
    } else {
        (0.26, 0.6)
    };
    let (nu, nv) = ((across / pitch).ceil() as i32, (along / pitch).ceil() as i32);
    for i in 0..nu {
        for j in 0..nv {
            let u0 = -0.5 * across + (i as f64 + 0.5) * across / nu as f64;
            let v0 = -0.5 * along + (j as f64 + 0.5) * along / nv as f64;
            let r = hash_pos(c[0] + u0, c[1] + v0, 0x5eed);
            if unit(r) >= keep as f32 {
                continue;
            }
            let u = (u0 + (unit(r.rotate_left(7)) as f64 - 0.5) * 0.7 * pitch).clamp(-0.5 * across + 0.03, 0.5 * across - 0.03);
            let v = (v0 + (unit(r.rotate_left(13)) as f64 - 0.5) * 0.7 * pitch).clamp(-0.5 * along + 0.03, 0.5 * along - 0.03);
            if (u - trunk).hypot(v) < TRUNK_CLEAR_M {
                continue;
            }
            let id = pick(&mix, unit(r.rotate_left(19)) as f64);
            if super::native_grass() && table()[id].id == "poa" {
                let room = (0.5 * across - u.abs()).min(0.5 * along - v.abs()).min((u - trunk).hypot(v) - TRUNK_CLEAR_M);
                if room < bed_grass_radius() {
                    continue;
                }
            }
            let (x, z) = (c[0] + ax[0] * u + az[0] * v, c[1] + ax[1] * u + az[1] * v);
            o.put(id, Site::Basin, x, b.pos[1] + v * slope + 0.014, z, grad, None, 1.0, 1.0);
        }
    }
    // Subtle low coastal tuft accents tucked strictly inside the cutout corners/edges
    // (staying clear of the trunk and sidewalk throughway while remaining legible to 55 m).
    let accents = ids(&[("agapanthus", 0.62), ("rosemary", 0.38)]);
    if !accents.is_empty() {
        let n_accents = if corridor_basin {
            3 + usize::from(unit(hash_pos(c[0], c[1], 0xacc1)) < 0.45)
        } else {
            2 + usize::from(unit(hash_pos(c[0], c[1], 0xacc1)) < 0.55)
        };
        let a0 = unit(hash_pos(c[0], c[1], 0xacc2)) as f64 * std::f64::consts::TAU;
        let hu = (0.5 * across - 0.15).max(0.08);
        let hv = (0.5 * along - 0.16).max(0.10);
        for q in 0..n_accents {
            let rq = hash_pos(c[0] + q as f64 * 0.41, c[1] - q as f64 * 0.33, 0xacc3);
            let ang = a0 + q as f64 * std::f64::consts::TAU / n_accents as f64 + (unit(rq) as f64 - 0.5) * 0.45;
            let u = (ang.cos() * hu * (0.68 + 0.28 * unit(rq.rotate_left(5)) as f64)).clamp(-hu, hu);
            let v = (ang.sin() * hv * (0.68 + 0.28 * unit(rq.rotate_left(9)) as f64)).clamp(-hv, hv);
            if (u - trunk).hypot(v) < TRUNK_CLEAR_M + 0.04 {
                continue;
            }
            let id = pick(&accents, unit(rq.rotate_left(13)) as f64);
            let is_rosemary = table()[id].id == "rosemary";
            let (x, z) = (c[0] + ax[0] * u + az[0] * v, c[1] + ax[1] * u + az[1] * v);
            let sc_xz = if is_rosemary {
                0.36 + 0.10 * unit(rq.rotate_left(17))
            } else {
                0.42 + 0.12 * unit(rq.rotate_left(17))
            };
            let sc_y = sc_xz * if is_rosemary { 0.72 } else { 0.78 };
            o.put_hv(id, Site::Basin, x, b.pos[1] + v * slope + 0.014, z, grad, None, sc_xz, sc_y, 1.0);
        }
    }
}

/// A planted strip round a street tree whose list record sites it in one: a
/// bed along the kerb (the curb side's furnishing zone) or along the property
/// line, as wide as the walk leaves beside its clear path
/// (`sidewalk-throughway-zone-sf`, `sidewalk-frontage-zone-sf`,
/// `sidewalk-furnishing-zone-sf`), at least the tree's basin; planted from a
/// scheme of two to four of the strip plants in drifts along it.
fn kerb_strip(w: &PropsWorld, e: &Entry, tree: &Prop, kind: Strip, basins: &[&Prop], o: &mut Out) {
    let Some((s_t, _, lat)) = project(e, tree.pos[0], tree.pos[2]) else { return };
    let k = if lat >= 0.0 { 0 } else { 1 };
    let walk = e.walks[k];
    let side = if k == 0 { 1.0 } else { -1.0 };
    let st = &w.std;
    let inner = e.half + w.street.o.curb_top_width;
    if !(walk > 0.0) || lat.abs() < e.half || lat.abs() > e.half + walk {
        return;
    }
    let basin = basins.iter().find(|b| (b.pos[0] - tree.pos[0]).hypot(b.pos[2] - tree.pos[2]) < 1.5).copied();
    let basin_across = basin.map_or(st.tree_basin[0][1], |b| b.scale[0] as f64);
    // the width the walk leaves beside its clear path (the default throughway, the frontage
    // zone); under the furnishing zone's minimum with trees, only the basin is planted.
    let room = walk - (inner - e.half) - st.sidewalk_throughway - st.sidewalk_frontage;
    // (at most twice the zone's minimum: the widest strips of the veg-front-gardens photographs, INFERRED.)
    let width = if room < st.furnishing_with_trees { basin_across } else { room.min(2.0 * st.furnishing_with_trees).max(basin_across) };
    let (u0, u1) = match kind {
        Strip::Curb => (inner, inner + width),
        Strip::Property => (e.half + walk - width, e.half + walk),
    };
    let h = hash_pos(tree.pos[0], tree.pos[2], 0x57a1);
    let len = STRIP_LEN_M[0] + (STRIP_LEN_M[1] - STRIP_LEN_M[0]) * unit(h) as f64;
    let (s0, s1) = ((s_t - 0.5 * len).max(e.trim_start + 0.5), (s_t + 0.5 * len).min(e.length - e.trim_end - 0.5));
    if s1 - s0 < 0.6 {
        return;
    }
    let ulat = 0.5 * (u0 + u1);
    let u_in0 = (u0 + 0.04).min(ulat);
    let u_in1 = (u1 - 0.04).max(ulat);
    let valid_at = |s: f64| -> bool {
        let (xm, zm, _) = at(e, s, side * ulat);
        let (x0, z0, _) = at(e, s, side * u_in0);
        let (x1, z1, _) = at(e, s, side * u_in1);
        !w.street.buildings.contains(xm, zm)
            && !w.street.buildings.contains(x0, z0)
            && !w.street.buildings.contains(x1, z1)
            && !crate::embarcadero_props::in_ferry_plaza_exclusion(xm, zm)
            && !crate::embarcadero_props::in_ferry_plaza_exclusion(x0, z0)
            && !crate::embarcadero_props::in_ferry_plaza_exclusion(x1, z1)
            && same_level(w, e, s, lat, xm, zm)
    };
    // Find the maximal valid contiguous span around the tree inside [s0, s1].
    let s_anchor = s_t.clamp(s0, s1);
    let (va, vb) = if valid_at(s_anchor) {
        let mut a = s_anchor;
        while a > s0 && valid_at((a - 0.20).max(s0)) {
            a = (a - 0.20).max(s0);
        }
        let mut b = s_anchor;
        while b < s1 && valid_at((b + 0.20).min(s1)) {
            b = (b + 0.20).min(s1);
        }
        (a, b)
    } else {
        (s0, s1)
    };
    if vb - va < 0.6 {
        return;
    }
    // Planar sidewalk gradient strictly inside [u_in0, u_in1] x [sa, sb] so the 15 cm
    // curb step never enters the bed or shrub slope shear.
    let strip_grad = |sa: f64, sb: f64| -> [f32; 2] {
        let sm = 0.5 * (sa + sb);
        let (_, _, f) = at(e, sm, side * ulat);
        let pad_s = 0.05 * (sb - sa);
        let (xa, za, _) = at(e, sa + pad_s, side * ulat);
        let (xb, zb, _) = at(e, sb - pad_s, side * ulat);
        let ds = ((sb - sa) - 2.0 * pad_s).max(0.1);
        let g_t = ((w.ground(xb, zb) - w.ground(xa, za)) / ds).clamp(-0.35, 0.35);
        let (x0, z0, _) = at(e, sm, side * u_in0);
        let (x1, z1, _) = at(e, sm, side * u_in1);
        let dn = side * (u_in1 - u_in0);
        let g_n = if dn.abs() > 0.08 {
            ((w.ground(x1, z1) - w.ground(x0, z0)) / dn).clamp(-0.12, 0.12)
        } else {
            0.0
        };
        [(g_t * f.tx + g_n * f.nx) as f32, (g_t * f.tz + g_n * f.nz) as f32]
    };
    let full_grad = strip_grad(va, vb);
    // Emit ONE continuous unbroken mulch bed spanning the entire [va, vb] strip
    // right around the tree trunk (splitting only on sharply curved curbs, with
    // segment centers >= 1.3 m apart so lattice deduplication never drops a piece).
    if let Some(bed) = index("bed") {
        let (xa, za, _) = at(e, va, side * ulat);
        let (xb, zb, _) = at(e, vb, side * ulat);
        let (xm, zm, _) = at(e, 0.5 * (va + vb), side * ulat);
        let sagitta = (xm - 0.5 * (xa + xb)).hypot(zm - 0.5 * (za + zb));
        let n_seg = if sagitta <= 0.045 { 1usize } else { ((vb - va) / 1.8).ceil().clamp(2.0, 4.0) as usize };
        let sp = &table()[bed];
        for seg_i in 0..n_seg {
            let mut a = va + seg_i as f64 * (vb - va) / n_seg as f64;
            let mut b = va + (seg_i + 1) as f64 * (vb - va) / n_seg as f64;
            if seg_i > 0 {
                a -= 0.05;
            }
            if seg_i + 1 < n_seg {
                b += 0.05;
            }
            let sm = 0.5 * (a + b);
            let (cx, cz, f) = at(e, sm, side * ulat);
            if crate::embarcadero_props::in_ferry_plaza_exclusion(cx, cz) {
                continue;
            }
            let grad = strip_grad(a, b);
            let mut y_base = f64::MIN;
            for iu in 0..3 {
                let u = u0 + 0.02 + (iu as f64 / 2.0) * (width - 0.04).max(0.0);
                for is in 0..5 {
                    let s = a + (is as f64 / 4.0) * (b - a);
                    let (px, pz, _) = at(e, s, side * u);
                    let plane_off = grad[0] as f64 * (px - cx) + grad[1] as f64 * (pz - cz);
                    y_base = y_base.max(w.ground(px, pz) - plane_off);
                }
            }
            let mut y_pos = y_base + 0.003;
            // Ensure the bed's +12 mm top rim clears the tree basin panel by >= 3 mm
            // across all 4 basin corners so the bed wraps the trunk with zero Z-fighting.
            if let Some(bs) = basin.filter(|_| kind == Strip::Curb) {
                let (bc, bax, baz) = basin_frame(bs);
                let bslope = basins::slope_of(bs.variant);
                let (ha, hc) = (0.5 * bs.scale[2] as f64, 0.5 * bs.scale[0] as f64);
                for &(su, sv) in &[(-hc, -ha), (-hc, ha), (hc, -ha), (hc, ha)] {
                    let px = bc[0] + bax[0] * su + baz[0] * sv;
                    let pz = bc[1] + bax[1] * su + baz[1] * sv;
                    let by = bs.pos[1] + sv * bslope;
                    let plane_off = grad[0] as f64 * (px - cx) + grad[1] as f64 * (pz - cz);
                    y_pos = y_pos.max(by - plane_off - 0.009);
                }
            }
            let yaw = f.tx.atan2(f.tz) as f32;
            let c = cell_of(sp, cx, cz);
            if o.taken.insert((bed as u16, c.0, c.1)) {
                let (seed, _, _, _, tint) = jitter(sp, cx, cz);
                o.push(GroundPlant {
                    species: bed as u16,
                    site: Site::Kerb,
                    pos: [cx, y_pos, cz],
                    yaw,
                    scale: [width as f32, 1.0, (b - a) as f32],
                    lean: 0.0,
                    tint,
                    grad,
                    seed,
                });
            }
        }
    }
    // the scheme: three to four lush Mediterranean SF strip plants in overlapping drifts (INFERRED).
    let all = ids(&[
        ("agapanthus", 0.24),
        ("rosemary", 0.18),
        ("ceanothus", 0.15),
        ("salvia", 0.12),
        ("lavender", 0.11),
        ("valerian", 0.10),
        ("aeonium", 0.05),
        ("alyssum", 0.05),
    ]);
    let fillers = ids(&[
        ("agapanthus", 1.0),
        ("valerian", 1.0),
        ("lavender", 1.0),
        ("alyssum", 1.0),
        ("rosemary", 1.0),
        ("ceanothus", 1.0),
    ]);
    let target_count = 3 + (unit(h.rotate_left(5)) * 1.99) as usize;
    let mut scheme: Vec<(usize, f64)> = vec![];
    for q in 0..10 {
        if scheme.len() >= target_count {
            break;
        }
        let id = pick(&all, unit(h.rotate_left(9 + 3 * q as u32)) as f64);
        if !scheme.iter().any(|s| s.0 == id) {
            scheme.push((id, 1.0 + unit(h.rotate_left(23 + q as u32)) as f64));
        }
    }
    if scheme.is_empty() {
        return;
    }
    // Pick the preferred species when its lattice cell is free, otherwise rotate through
    // companion species in the strip scheme & lush fillers so 0.8 m lattice cells never
    // leave bare gaps in the dense curbside planting pile.
    let pick_free = |o: &Out, pref: usize, x: f64, z: f64, rot: usize| -> Option<usize> {
        let free = |id: usize| {
            let c = cell_of(&table()[id], x, z);
            !o.taken.contains(&(id as u16, c.0, c.1))
        };
        if free(pref) {
            return Some(pref);
        }
        for k in 0..scheme.len() {
            let id = scheme[(rot + k) % scheme.len()].0;
            if free(id) {
                return Some(id);
            }
        }
        for k in 0..fillers.len() {
            let id = fillers[(rot + k) % fillers.len()].0;
            if free(id) {
                return Some(id);
            }
        }
        None
    };
    // Lush staggered curbside planting grid: continuous overlapping shrub & perennial pile
    // with ~15% organic breathing room along the front curb rim and strip ends so warm
    // redwood bark mulch and fallen leaves peek naturally around the foliage mass.
    let mean_spread = scheme.iter().map(|s| 0.5 * (table()[s.0].spread_m[0] + table()[s.0].spread_m[1]) as f64).sum::<f64>() / scheme.len() as f64;
    let pitch = (mean_spread * 0.43).clamp(0.24, 0.44);
    let nu = ((u1 - u0) / pitch).round().max(if u1 - u0 >= 0.74 { 2.0 } else { 1.0 }) as i32;
    let nv = ((vb - va) / pitch).round().max(3.0) as i32;
    let u_step = (u1 - u0) / nu as f64;
    let s_step = (vb - va) / nv as f64;
    for i in 0..nu {
        for j in 0..nv {
            let u = u0 + (i as f64 + 0.5) * u_step;
            let stagger = if i % 2 == 1 { 0.35 * s_step } else { 0.0 };
            let s = va + (j as f64 + 0.5) * s_step + stagger;
            let r = hash_pos(s, u + e.half * 13.0 + tree.pos[0], 0x91a7);
            // Leave organic breathing pockets along the front curb rim & ends so warm mulch peeks through.
            let is_outer_rim = (kind == Strip::Curb && i == 0) || j == 0 || j + 1 == nv;
            if is_outer_rim && unit(r.rotate_left(29)) < 0.22 {
                continue;
            }
            let du = (unit(r) as f64 - 0.5) * 0.42 * u_step;
            let ds = (unit(r.rotate_left(11)) as f64 - 0.5) * 0.52 * s_step;
            let u_lo = if kind == Strip::Curb { u0 + 0.15 } else { u0 + 0.10 };
            let u_hi = if kind == Strip::Curb { u1 - 0.10 } else { u1 - 0.15 };
            let u_clamped = (u + du).clamp(u_lo.min(ulat), u_hi.max(ulat));
            let s_clamped = (s + ds).clamp(va + 0.16, vb - 0.16);
            let (x, z, _) = at(e, s_clamped, side * u_clamped);
            if (x - tree.pos[0]).hypot(z - tree.pos[2]) < 0.21
                || w.street.buildings.contains(x, z)
                || crate::embarcadero_props::in_ferry_plaza_exclusion(x, z)
                || !same_level(w, e, s_clamped, lat, x, z)
            {
                continue;
            }
            // drifts: the species follows a slow field along the strip, mixed at its edges.
            let drift = ((s_clamped / (2.2 * pitch)).floor() as i64 * 7919 + (h as i64 & 0xff)) as u32;
            let pickv = 0.75 * unit(drift.wrapping_mul(0x9e37_79b9)) as f64 + 0.25 * unit(r.rotate_left(17)) as f64;
            let pref = pick(&scheme, pickv);
            let Some(id) = pick_free(o, pref, x, z, (i as usize + j as usize) + (r as usize & 7)) else { continue };
            let y = w.ground(x, z) + 0.020;
            let sp = &table()[id];
            // Keep broad horizontal overlap while holding curbside shrub heights to a natural
            // knee-high California garden profile (~0.35-0.65 m) rather than a tall hedge wall.
            let fit_xz = ((u1 - u0) / sp.spread_m[1] as f64 * 1.04).clamp(0.68, 1.08) as f32;
            let fit_y = fit_xz * if is_outer_rim { 0.68 } else { 0.78 };
            o.put_hv(id, Site::Kerb, x, y, z, full_grad, None, fit_xz, fit_y, 1.0);
        }
    }
    // Lush low trunk-hugging understory cluster (0.25..0.42 m around the trunk) so the trunk
    // emerges from overlapping foliage while letting warm bark mulch peek naturally at its foot.
    let collar_ring = ids(&[("agapanthus", 0.34), ("rosemary", 0.22), ("salvia", 0.16), ("lavender", 0.14), ("valerian", 0.14)]);
    let n_collar = 4;
    let a0 = unit(h.rotate_left(13)) as f64 * std::f64::consts::TAU;
    for q in 0..n_collar {
        let rq = hash_pos(tree.pos[0] + q as f64 * 0.37, tree.pos[2] - q as f64 * 0.29, 0x7a0c);
        let ang = a0 + q as f64 * std::f64::consts::TAU / n_collar as f64 + (unit(rq) as f64 - 0.5) * 0.35;
        let rad = 0.25 + 0.17 * unit(rq.rotate_left(7)) as f64;
        let (x, z) = (tree.pos[0] + ang.cos() * rad, tree.pos[2] + ang.sin() * rad);
        let Some((sc, _, lat_c)) = project(e, x, z) else { continue };
        let u_abs = lat_c.abs();
        if sc < va + 0.12 || sc > vb - 0.12 || u_abs < u0 + 0.10 || u_abs > u1 - 0.08 {
            continue;
        }
        if w.street.buildings.contains(x, z) || crate::embarcadero_props::in_ferry_plaza_exclusion(x, z) || !same_level(w, e, sc, lat, x, z) {
            continue;
        }
        let pref = pick(&collar_ring, unit(rq.rotate_left(15)) as f64);
        let Some(id) = pick_free(o, pref, x, z, q + (rq as usize & 7)) else { continue };
        let sp = &table()[id];
        let fit_xz = ((u1 - u0) / sp.spread_m[1] as f64 * 0.90).clamp(0.62, 0.96) as f32;
        o.put_hv(id, Site::Kerb, x, w.ground(x, z) + 0.020, z, full_grad, None, fit_xz, fit_xz * 0.68, 1.0);
    }
    // a little litter and a weed or two in the bed (INFERRED).
    for q in 0..3 {
        let r = hash_pos(tree.pos[0] + q as f64, tree.pos[2], 0x11e7);
        if unit(r) > 0.45 {
            continue;
        }
        let s = va + (vb - va) * unit(r.rotate_left(3)) as f64;
        let u = u0 + (u1 - u0) * unit(r.rotate_left(7)) as f64;
        let (x, z, _) = at(e, s, side * u);
        if crate::embarcadero_props::in_ferry_plaza_exclusion(x, z) || !same_level(w, e, s, lat, x, z) {
            continue;
        }
        let id = if q == 0 { index("litter") } else { index(if unit(r.rotate_left(9)) < 0.5 { "poa" } else { "dandelion" }) };
        if let Some(id) = id {
            if super::native_grass() && table()[id].id == "poa"
                && (u - u0).min(u1 - u).min(s - va).min(vb - s) < bed_grass_radius()
            {
                continue;
            }
            o.put(id, Site::Kerb, x, w.ground(x, z) + 0.020, z, full_grad, None, 1.0, 1.0);
        }
    }
}

/// The facade along footway side `k` at station `s`: the lateral (unsigned, from
/// the centreline) of the first drawn building met going out from the property
/// line's inside, or None.
pub fn facade(w: &PropsWorld, e: &Entry, k: usize, s: f64) -> Option<f64> {
    let side = if k == 0 { 1.0 } else { -1.0 };
    let line = e.half + e.walks[k];
    let mut u = line - FACADE_REACH_M[0];
    while u <= line + FACADE_REACH_M[1] {
        let (x, z, _) = at(e, s, side * u);
        if w.street.buildings.contains(x, z) {
            return Some(u);
        }
        u += 0.05;
    }
    None
}

fn bed_grass_radius() -> f64 {
    f64::from(0.5 * table()[index("red-fescue").unwrap()].spread_m[1] * 0.65)
}

/// The weeds of the pavement's joints along both footways: the gutter's joint
/// at the kerb face, the curb's back joint, the wall's foot; spaced by the
/// joint's mean gap over the street's pavement-condition density, in small
/// clusters, kept out of the basins.
fn cracks(w: &PropsWorld, e: &Entry, basins: &[&Prop], o: &mut Out) {
    let pci = pavement().and_then(|p| {
        let gs = eo_data::groundscale::scale();
        let f = station_at(e, 0.5 * e.length, false);
        p.segment_at([f.x / gs, f.z / gs], Some([f.tx, f.tz]), 20.0, 30.0).map(|(seg, _)| seg.pci)
    });
    let dens = pci_density(pci);
    let distress = eo_street::options::pavement_distress();
    let gutter = ids(&[("moss", 0.35), ("poa", 0.3), ("dandelion", 0.15), ("sowthistle", 0.12), ("alyssum", 0.08)]);
    let kerb = ids(&[("moss", 0.25), ("poa", 0.35), ("dandelion", 0.15), ("alyssum", 0.15), ("plantain", 0.1)]);
    let wall = ids(&[("alyssum", 0.24), ("poa", 0.2), ("dandelion", 0.14), ("sowthistle", 0.2), ("valerian", 0.1), ("moss", 0.12)]);
    let curb = w.street.o.curb_top_width;
    for k in 0..2 {
        let walk = e.walks[k];
        if !(walk > 0.0) {
            continue;
        }
        let side = if k == 0 { 1.0 } else { -1.0 };
        for (line, mean, mix) in [(0u32, GAP_GUTTER_M, &gutter), (1, GAP_KERB_M, &kerb), (2, GAP_WALL_M, &wall)] {
            // 311 does not locate plantable gaps in a gutter. Keep wall
            // roots and reserve broken gutters for the procedural preview.
            if distress && (line == 1 || (line == 0 && eo_street::options::sf_street_profiles())) {
                continue;
            }
            let broken_edge = distress && line == 0;
            if super::native_grass() && line != 2 && !broken_edge {
                continue;
            }
            let (a, b) = (e.trim_start + 0.3, e.length - e.trim_end - 0.3);
            let mut s = a;
            let mut n = 0u32;
            while s < b {
                let r = hash_pos(s + line as f64 * 1000.0, e.half + k as f64 * 77.0 + e.points[0][0], 0xc4ac);
                n += 1;
                let gap = -(1.0 - unit(r) as f64 * 0.999).ln() * mean / dens;
                s += gap.max(0.15);
                if s >= b {
                    break;
                }
                let lat = match line {
                    0 => Some(e.half - 0.02),
                    1 => Some(inner_joint(e, curb)),
                    // Wall-foot weeds only along actual building facades — never out in the
                    // middle of open concrete waterfront promenades (e.g. Embarcadero).
                    _ => facade(w, e, k, s).map(|u| u - 0.04),
                };
                let Some(lat) = lat else { continue };
                // a cluster of one to four, a hand's breadth apart along the joint.
                let m = 1 + (unit(r.rotate_left(5)) * unit(r.rotate_left(6)) * 3.99) as u32;
                let id0 = pick(mix, unit(r.rotate_left(9)) as f64);
                for q in 0..if distress { 1 } else { m } {
                    let rq = r.rotate_left(11 + q).wrapping_mul(0x2c1b_3c6d) ^ n;
                    let ss = s + (unit(rq) as f64 - 0.5) * 0.4;
                    if e.in_yield_span(ss) || e.walk_yield_spans[k].iter().any(|sp| ss >= sp[0] && ss <= sp[1]) {
                        continue;
                    }
                    let id = if unit(rq.rotate_left(2)) < 0.6 { id0 } else { pick(mix, unit(rq.rotate_left(4)) as f64) };
                    let sp: &Species = &table()[id];
                    if super::native_grass() && (q > 0 || (!broken_edge && sp.id == "poa")) {
                        continue;
                    }
                    // the plant's foot in the joint, its body leaning out of it.
                    let off = 0.15 * sp.spread_m[0] as f64;
                    let u = match line {
                        0 => lat - off,
                        1 => lat + off,
                        _ => lat - off,
                    };
                    let (x, z, f) = at(e, ss, side * u);
                    if crate::embarcadero_props::in_ferry_plaza_exclusion(x, z)
                        || crate::market_street_props::in_market_hardscape_exclusion(x, z)
                        || crate::stockton_tunnel_props::in_stockton_hardscape_exclusion(x, z)
                    {
                        continue;
                    }
                    if basins.iter().any(|bs| in_basin(bs, x, z, 0.05)) || w.street.buildings.contains(x, z) {
                        continue;
                    }
                    // Verify against the solved street mesh so crack weeds NEVER sprout inside
                    // a crossing road's drivable lane (e.g. double-yellow centerline on tapered
                    // arterials) or inside a pedestrian curb ramp!
                    let layers_here = w.street.paved_layers(x, z);
                    if line == 0 {
                        if broken_edge && (!eo_street::options::gutter_opening(x, z)
                            || !layers_here.iter().any(|(_, l)| matches!(l, eo_street::Layer::Carriageway))
                            || layers_here.iter().any(|(_, l)| matches!(l, eo_street::Layer::Marking | eo_street::Layer::Ramp
                                | eo_street::Layer::Sidewalk | eo_street::Layer::CurbTop | eo_street::Layer::CurbFace)))
                        {
                            continue;
                        }
                        let (wx, wz, _) = at(e, ss, side * (lat + 0.35));
                        let (rx, rz, _) = at(e, ss, side * (lat - 0.35));
                        let walk_ok = w.street.paved_layers(wx, wz).iter().any(|(_, l)| {
                            matches!(l, eo_street::Layer::Sidewalk | eo_street::Layer::CurbTop)
                        });
                        let road_ok = w.street.paved_layers(rx, rz).iter().any(|(_, l)| {
                            matches!(l, eo_street::Layer::Carriageway)
                        });
                        if !walk_ok || !road_ok {
                            continue;
                        }
                    } else if layers_here.iter().any(|(_, l)| {
                        matches!(l, eo_street::Layer::Carriageway | eo_street::Layer::Marking | eo_street::Layer::Ramp)
                    }) {
                        continue;
                    }
                    // a moss along a joint is a strip of it, laid along the joint.
                    let moss = sp.id == "moss";
                    let yaw = moss.then(|| f.tx.atan2(f.tz) as f32);
                    let stretch = if moss { 1.6 + 1.4 * unit(rq.rotate_left(8)) } else { 1.0 };
                    // (smaller in the gutter, where traffic and sweeping keep them.)
                    let mut scale = if line == 0 { 0.8 } else { 1.0 };
                    let mut y = w.ground(x, z);
                    if distress {
                        if broken_edge {
                            let Some(&(road, _)) = layers_here.iter()
                                .filter(|(_, l)| *l == eo_street::Layer::Carriageway)
                                .min_by(|a, b| (a.0 - y).abs().total_cmp(&(b.0 - y).abs())) else { continue };
                            y = road;
                            scale = 0.58;
                        }
                        let cell = eo_street::options::FATIGUE_PIECE_M * 2.0;
                        let gap = (u16::MAX, (x / cell).floor() as i64, (z / cell).floor() as i64);
                        if o.taken.contains(&gap) {
                            continue;
                        }
                        let count = o.plants.len();
                        o.put(id, Site::Crack, x, y, z, crack_grad_at(w, x, z, f.tx, f.tz), yaw, scale, 1.0);
                        if o.plants.len() > count {
                            o.taken.insert(gap);
                        }
                    } else {
                        o.put(id, Site::Crack, x, y, z, crack_grad_at(w, x, z, f.tx, f.tz), yaw, scale, stretch);
                    }
                }
            }
        }
    }
}

/// The curb's back joint (unsigned lateral): where the walk's slab meets the curb's top.
fn inner_joint(e: &Entry, curb_top: f64) -> f64 {
    e.half + curb_top
}

/// Smooth 2D clumping field in [0, 1] (`period` m wavelength) for organic coastal grass
/// tussock patches across unpaved street verges (bare soil between natural clumps).
fn verge_clump(x: f64, z: f64, period: f64) -> f64 {
    clump(x, z, period)
}

/// `verge_clump`'s field, for any ground: its mean is a half.
pub(super) fn clump(x: f64, z: f64, period: f64) -> f64 {
    let (fx, fz) = ((x / period).floor(), (z / period).floor());
    let (tx, tz) = (x / period - fx, z / period - fz);
    let (ux, uz) = (tx * tx * (3.0 - 2.0 * tx), tz * tz * (3.0 - 2.0 * tz));
    let c = |ix: f64, iz: f64| unit(hash_pos(ix, iz, 0x7e49)) as f64;
    let a = c(fx, fz) + (c(fx + 1.0, fz) - c(fx, fz)) * ux;
    let b = c(fx, fz + 1.0) + (c(fx + 1.0, fz + 1.0) - c(fx, fz + 1.0)) * ux;
    a + (b - a) * uz
}

/// Whether `(x, z)` lies on unpaved verge soil (never hardscape paving, inside a building,
/// or on the paved Ferry Building plaza / Embarcadero promenade apron).
fn is_verge_soil(w: &PropsWorld, x: f64, z: f64) -> bool {
    if w.street.buildings.contains(x, z)
        || crate::embarcadero_props::in_ferry_plaza_exclusion(x, z)
        || crate::market_street_props::in_market_hardscape_exclusion(x, z)
        || crate::stockton_tunnel_props::in_stockton_hardscape_exclusion(x, z)
    {
        return false;
    }
    // Street triangles end at many paved forecourts. Their absence is
    // insufficient evidence of soil. Use the same cover as terrain shading.
    if super::native_grass() {
        let tone = eo_landmarks::ground_cover::installed().and_then(|c| c.tone_name_at(x, z));
        if !matches!(tone, Some("grass" | "dryGrass" | "understory" | "bareEarth" | "urbanLot" | "wildGrass" | "wildScrub")) {
            return false;
        }
    }
    match w.street.paved_layer_at(x, z) {
        // An opening cuts away the walk. Its lip must not seed a new
        // sidewalk-to-soil transition or a field of verge plants.
        None => !w.ground_openings.iter().any(|r| r.touches(x, z, 0.)),
        Some(eo_street::Layer::Verge | eo_street::Layer::Ground) => true,
        _ => false,
    }
}

/// Whether `(x, z)` is clear of every surveyed street/corridor tree or palm trunk (`r_clear` m).
fn clear_of_surveyed_trunks(w: &PropsWorld, x: f64, z: f64, r_clear: f64) -> bool {
    let cell = crate::SURVEYED_CELL_M;
    let (cx, cz) = ((x / cell).floor() as i32, (z / cell).floor() as i32);
    for dz in -1..=1 {
        for dx in -1..=1 {
            let Some(list) = w.tree_cells.get(&(cx + dx, cz + dz)) else { continue };
            for &id in list {
                let t = crate::trees::record(w, id);
                if (t.x - x).hypot(t.z - z) < r_clear {
                    return false;
                }
            }
        }
    }
    true
}

/// How far past the walk a verge (and a vacant parcel's weeds) is planted (m).
const VERGE_REACH_M: f64 = 8.6;

/// Organic 3D coastal grass tufts, arching strap-leaf sedge tussocks, and low mossy ground
/// patches across unpaved street verges beside sidewalks (e.g. Market Street brick-to-verge
/// borders): clumped naturally into multi-tuft islands so bare dark loam shows between
/// tussocks, keeping clean clearance from paving edges, curb edging, buildings, roadways,
/// tree basins, and palm/tree trunks.
fn verge_tufts(w: &PropsWorld, e: &Entry, props: &[Prop], basins: &[&Prop], o: &mut Out) {
    let grass_mix = ids(&[("poa", 0.74), ("moss", 0.16), ("plantain", 0.10)]);
    let edge_mix = ids(&[("poa", 0.72), ("moss", 0.18), ("plantain", 0.10)]);
    let poa_id = index("poa");
    let strap_id = index("agapanthus");
    let corridor_on = eo_landmarks::ground_cover::corridor_grass();
    let vacant_edge_mix = ids(&[
        ("poa", 0.30),
        ("plantain", 0.17),
        ("dandelion", 0.14),
        ("sowthistle", 0.11),
        ("alyssum", 0.08),
        ("valerian", 0.06),
        ("moss", 0.07),
        ("litter", 0.07),
    ]);
    let vacant_core_mix = ids(&[
        ("poa", 0.34),
        ("sowthistle", 0.18),
        ("dandelion", 0.16),
        ("plantain", 0.14),
        ("valerian", 0.10),
        ("alyssum", 0.08),
    ]);
    let vacant_low_mix = ids(&[("poa", 0.42), ("plantain", 0.24), ("dandelion", 0.16), ("alyssum", 0.10), ("moss", 0.08)]);
    let litter_id = index("litter");
    if grass_mix.is_empty() {
        return;
    }
    let trunks: Vec<[f64; 2]> = props
        .iter()
        .filter(|p| matches!(p.model, Model::Tree | Model::Palm))
        .map(|p| [p.pos[0], p.pos[2]])
        .collect();
    // Walk the full ribbon length (including trimmed junction approaches where wide corner
    // sidewalks border unpaved street verges, e.g. Market St), relying on strict surface,
    // roadway, level, slope, basin, and trunk clearance checks at every point.
    let (s0, s1) = (0.5_f64, e.length - 0.5);
    if s1 <= s0 {
        return;
    }
    let clear_point = |walk_y: f64, x: f64, z: f64, f: &eo_street::plan::Frame, pad: f64, r_trunk: f64| -> bool {
        if !is_verge_soil(w, x, z) {
            return false;
        }
        let pad = if super::native_grass() { pad.max(super::spacing::diameter() * 0.5) } else { pad };
        if super::native_grass() {
            let d = pad * std::f64::consts::FRAC_1_SQRT_2;
            for a in [-d, d] {
                for b in [-d, d] {
                    if !is_verge_soil(w, x + a * f.nx + b * f.tx, z + a * f.nz + b * f.tz) {
                        return false;
                    }
                }
            }
        }
        // Keep clean margin (`pad` m) from brick/concrete paving edges, edging curbs, and walls
        // so overarching grass or strap blades never clip into hardscape or storefront plinths.
        for (dx, dz) in [(f.nx * pad, f.nz * pad), (-f.nx * pad, -f.nz * pad), (f.tx * pad, f.tz * pad), (-f.tx * pad, -f.tz * pad)] {
            if !is_verge_soil(w, x + dx, z + dz) {
                return false;
            }
        }
        if w.roadway.hit(x, z, 0.35 + pad * 0.5).is_some() {
            return false;
        }
        // Stay on a real graded street verge (within `verge_max_drop` of the adjacent walk,
        // and off steep retaining-wall slopes).
        let gy = w.ground(x, z);
        if (gy - walk_y).abs() > w.street.o.verge_max_drop {
            return false;
        }
        let d = 0.35;
        let gx = (w.ground(x + d, z) - w.ground(x - d, z)) / (2.0 * d);
        let gz = (w.ground(x, z + d) - w.ground(x, z - d)) / (2.0 * d);
        if gx.hypot(gz) > 0.65 {
            return false;
        }
        if basins.iter().any(|bs| in_basin(bs, x, z, 0.08 + pad * 0.3)) {
            return false;
        }
        if trunks.iter().any(|t| (t[0] - x).hypot(t[1] - z) < r_trunk) {
            return false;
        }
        clear_of_surveyed_trunks(w, x, z, r_trunk)
    };

    // Find the sidewalk-to-verge soil boundary `(u_edge, walk_y)` outside the kerb on `side`
    // at station `s`: requires real sidewalk/ramp paving immediately inward of unpaved soil.
    let verge_edge = |s: f64, side: f64, walk: f64| -> Option<(f64, f64)> {
        let nominal = e.half + walk;
        let f = station_at(e, s, false);
        let check = |u_in: f64, u_out: f64| -> Option<(f64, f64)> {
            let (ix, iz) = (f.x + f.nx * side * u_in, f.z + f.nz * side * u_in);
            let (ox, oz) = (f.x + f.nx * side * u_out, f.z + f.nz * side * u_out);
            let in_walk = matches!(
                w.street.paved_layer_at(ix, iz),
                Some(eo_street::Layer::Sidewalk | eo_street::Layer::Ramp | eo_street::Layer::CurbTop)
            );
            if in_walk && is_verge_soil(w, ox, oz) {
                Some((u_out, w.ground(ix, iz)))
            } else {
                None
            }
        };
        // Fast path: nominal footway outer line.
        if let Some(hit) = check(nominal - 0.35, nominal + 0.25) {
            return Some(hit);
        }
        // Trimmed corner returns or widened sidewalks: scan outward from mid-walk.
        let mut u = (e.half + 0.8).max(nominal - 3.0);
        let u_max = nominal + 3.0;
        while u <= u_max {
            if let Some(hit) = check(u - 0.45, u + 0.15) {
                return Some(hit);
            }
            u += 0.5;
        }
        None
    };

    const FIELD_STEP_S: f64 = 0.56;
    const FIELD_STEP_U: f64 = 0.56;

    for k in 0..2 {
        let walk = e.walks[k];
        if !(walk > 0.0) {
            continue;
        }
        let side = if k == 0 { 1.0 } else { -1.0 };
        let outer = e.half + walk;

        let mut s = s0;
        while s < s1 {
            let Some((u_edge, walk_y)) = verge_edge(s, side, walk) else {
                s += FIELD_STEP_S * 1.5;
                continue;
            };

            // 1. Verge-edge seam tufts tucked cleanly just past the sidewalk/curb edging (0.28..0.62 m),
            //    keeping >= 24 cm clearance so overarching grass blades kiss the edging without clipping brick.
            let re = hash_pos(s + 31.0, outer + k as f64 * 19.0 + e.points[0][0], 0x7e01);
            let edge_du = 0.28 + 0.34 * unit(re.rotate_left(5)) as f64;
            let edge_ss = (s + (unit(re.rotate_left(11)) as f64 - 0.5) * 0.42).clamp(0.2, e.length - 0.2);
            let (ex, ez, ef) = at(e, edge_ss, side * (u_edge + edge_du));
            let in_vacant_parcel = corridor_on && eo_landmarks::ground_cover::in_market_vacant_parcel(ex, ez);
            if in_vacant_parcel {
                // (`--corridor-grass`) Market Street open/vacant parcel: cohesive curb-hugging
                // California coastal weed & dry grass ribbon + dry leaf/grit apron, then grouped
                // interior colonies with warm olive-straw coastal tinting (zero isolated dark dots).
                let dry_tint = |r: u32, sp_id: &str| -> [f32; 3] {
                    let v = unit(r.rotate_left(31));
                    if sp_id == "poa" {
                        [1.18 + 0.18 * v, 1.02 + 0.08 * v, 0.64 + 0.14 * v]
                    } else if matches!(sp_id, "sowthistle" | "dandelion" | "plantain") {
                        [1.10 + 0.12 * v, 0.98 + 0.08 * v, 0.72 + 0.12 * v]
                    } else {
                        [1.04 + 0.08 * v, 0.98 + 0.06 * v, 0.86 + 0.10 * v]
                    }
                };
                // 1a. Dense curb/sidewalk-edge coastal weed, dry grass & earth/litter seam (0.16..1.85 m).
                for band in 0..3u32 {
                    let rb = hash_pos(s * 1.7 + band as f64 * 13.3, outer + k as f64 * 23.0, 0x7c10 + band);
                    let b_du = match band {
                        0 => 0.18 + 0.34 * unit(rb.rotate_left(5)) as f64,
                        1 => 0.56 + 0.58 * unit(rb.rotate_left(5)) as f64,
                        _ => 1.15 + 0.72 * unit(rb.rotate_left(5)) as f64,
                    };
                    let b_ss = (s + (unit(rb.rotate_left(11)) as f64 - 0.5) * 0.40).clamp(0.2, e.length - 0.2);
                    let (bx, bz, bf) = at(e, b_ss, side * (u_edge + b_du));
                    let edge_p = 0.58 * verge_clump(bx, bz, 2.2) + 0.42 * verge_clump(bx - 4.7, bz + 7.9, 0.85);
                    let thresh = if band == 0 { 0.68 + 0.30 * edge_p } else { 0.56 + 0.38 * edge_p };
                    if (unit(rb) as f64) < thresh && clear_point(walk_y, bx, bz, &bf, 0.18, 0.72) {
                        let id = pick(&vacant_edge_mix, unit(rb.rotate_left(17)) as f64);
                        let sp = &table()[id];
                        let sc = match sp.id.as_str() {
                            "moss" => 1.65 + 0.90 * unit(rb.rotate_left(23)),
                            "litter" => 1.35 + 0.70 * unit(rb.rotate_left(23)),
                            "poa" => 1.05 + 0.62 * unit(rb.rotate_left(23)),
                            "valerian" | "sowthistle" => 0.85 + 0.46 * unit(rb.rotate_left(23)),
                            _ => 0.98 + 0.50 * unit(rb.rotate_left(23)),
                        };
                        let flat = matches!(sp.id.as_str(), "moss" | "litter");
                        let yaw = flat.then(|| bf.tx.atan2(bf.tz) as f32);
                        let stretch = if flat { 1.50 + 0.85 * unit(rb.rotate_left(27)) } else { 1.0 };
                        o.put_tinted(id, Site::Crack, bx, w.ground(bx, bz), bz, grad_at(w, bx, bz), yaw, sc, sc, stretch, dry_tint(rb, &sp.id));
                        if let Some(lid) = litter_id {
                            if band <= 1 && unit(rb.rotate_left(29)) < 0.70 {
                                let lx = bx + bf.tx * (unit(rb.rotate_left(7)) as f64 - 0.5) * 0.36 + bf.nx * side * 0.16;
                                let lz = bz + bf.tz * (unit(rb.rotate_left(7)) as f64 - 0.5) * 0.36 + bf.nz * side * 0.16;
                                if clear_point(walk_y, lx, lz, &bf, 0.18, 0.68) {
                                    let lsc = 1.30 + 0.60 * unit(rb.rotate_left(13));
                                    o.put_tinted(lid, Site::Crack, lx, w.ground(lx, lz), lz, grad_at(w, lx, lz), Some(bf.tx.atan2(bf.tz) as f32), lsc, lsc, 1.55, [1.02, 0.94, 0.82]);
                                }
                            }
                        }
                    }
                }
                // 1b. Cohesive multi-species California coastal weed & dry-grass drift islands across
                //     the open parcel interior (1.20..18.0 m) grounded in litter aprons (no isolated dots).
                let mut du = 1.20;
                while du <= 18.0 {
                    let r = hash_pos(s * 1.3 + du * 7.1, outer + k as f64 * 53.0 + e.points[0][1], 0x7c20);
                    let ss = (s + (unit(r.rotate_left(3)) as f64 - 0.5) * 0.46).clamp(0.2, e.length - 0.2);
                    let uu = u_edge + du + (unit(r.rotate_left(9)) as f64 - 0.5) * 0.40;
                    let (x, z, f) = at(e, ss, side * uu);
                    if w.street.buildings.contains(x, z) || w.roadway.hit(x, z, 0.35).is_some() {
                        break;
                    }
                    let colony = 0.64 * verge_clump(x, z, 2.80) + 0.36 * verge_clump(x + 9.7, z - 6.3, 1.05);
                    if colony > 0.34 && (unit(r) as f64) < ((colony - 0.28) * 1.30).min(0.86) && clear_point(walk_y, x, z, &f, 0.28, 0.72) {
                        let cid = pick(&vacant_core_mix, unit(r.rotate_left(15)) as f64);
                        let csp = &table()[cid];
                        let csc = match csp.id.as_str() {
                            "poa" => 1.15 + 0.65 * unit(r.rotate_left(21)),
                            "valerian" | "sowthistle" => 0.90 + 0.48 * unit(r.rotate_left(21)),
                            _ => 1.00 + 0.52 * unit(r.rotate_left(21)),
                        };
                        o.put_tinted(cid, Site::Crack, x, w.ground(x, z), z, grad_at(w, x, z), None, csc, csc, 1.0, dry_tint(r, &csp.id));
                        // Ring the colony core with 4 tight companion weeds/grasses + grounding litter aprons.
                        for m in 0..4u32 {
                            let rm = r.rotate_left(7 + m * 7);
                            let ang = (m as f64 * 0.25 + unit(rm) as f64 * 0.22) * std::f64::consts::TAU;
                            let rad = 0.22 + 0.34 * unit(rm.rotate_left(5)) as f64;
                            let (sx, sz) = (x + ang.cos() * rad, z + ang.sin() * rad);
                            if !clear_point(walk_y, sx, sz, &f, 0.24, 0.72) {
                                continue;
                            }
                            let sid = if m == 3 {
                                litter_id.unwrap_or_else(|| pick(&vacant_low_mix, unit(rm.rotate_left(11)) as f64))
                            } else {
                                pick(&vacant_low_mix, unit(rm.rotate_left(11)) as f64)
                            };
                            let ssp = &table()[sid];
                            let ssc = if ssp.id == "litter" {
                                1.45 + 0.70 * unit(rm.rotate_left(17))
                            } else if ssp.id == "moss" {
                                1.75 + 0.85 * unit(rm.rotate_left(17))
                            } else {
                                0.92 + 0.54 * unit(rm.rotate_left(17))
                            };
                            let stretch = if matches!(ssp.id.as_str(), "litter" | "moss") { 1.48 } else { 1.0 };
                            o.put_tinted(sid, Site::Crack, sx, w.ground(sx, sz), sz, grad_at(w, sx, sz), None, ssc, ssc, stretch, dry_tint(rm, &ssp.id));
                        }
                    }
                    du += 0.64;
                }
                s += 0.38;
                continue;
            }
            let edge_patch = 0.6 * verge_clump(ex, ez, 2.0) + 0.4 * verge_clump(ex - 5.1, ez + 8.3, 0.9);
            if (unit(re) as f64) < (0.35 + 0.55 * edge_patch) && clear_point(walk_y, ex, ez, &ef, 0.24, 0.72) {
                let id = pick(&edge_mix, unit(re.rotate_left(17)) as f64);
                let sp = &table()[id];
                let scale = if sp.id == "poa" {
                    0.85 + 0.50 * unit(re.rotate_left(23))
                } else if sp.id == "moss" {
                    1.75 + 0.95 * unit(re.rotate_left(23))
                } else {
                    0.95 + 0.45 * unit(re.rotate_left(23))
                };
                let moss = sp.id == "moss";
                let yaw = moss.then(|| ef.tx.atan2(ef.tz) as f32);
                let stretch = if moss { 1.5 + 0.9 * unit(re.rotate_left(27)) } else { 1.0 };
                o.put(id, Site::Crack, ex, w.ground(ex, ez), ez, grad_at(w, ex, ez), yaw, scale, stretch);
                // Add a tight companion grass tuft beside strong edge clusters.
                if let Some(pid) = poa_id {
                    if edge_patch > 0.48 && unit(re.rotate_left(29)) < 0.65 {
                        let cx = ex + ef.tx * (unit(re.rotate_left(7)) as f64 - 0.5) * 0.44 + ef.nx * side * 0.18;
                        let cz = ez + ef.tz * (unit(re.rotate_left(7)) as f64 - 0.5) * 0.44 + ef.nz * side * 0.18;
                        if clear_point(walk_y, cx, cz, &ef, 0.24, 0.72) {
                            let cscale = 0.85 + 0.45 * unit(re.rotate_left(13));
                            o.put(pid, Site::Crack, cx, w.ground(cx, cz), cz, grad_at(w, cx, cz), None, cscale, 1.0);
                        }
                    }
                }
            }

            // 2. Clumped 3D coastal grass & arching strap-sedge tussocks across the full unpaved
            //    verge width (0.70..8.6 m), stopping cleanly before storefront walls or other roads.
            let mut du = 0.70;
            while du <= VERGE_REACH_M {
                let r = hash_pos(s * 1.3 + du * 7.1, outer + k as f64 * 53.0 + e.points[0][1], 0x7e02);
                let ss = (s + (unit(r.rotate_left(3)) as f64 - 0.5) * 0.44).clamp(0.2, e.length - 0.2);
                let uu = u_edge + du + (unit(r.rotate_left(9)) as f64 - 0.5) * 0.38;
                let (x, z, f) = at(e, ss, side * uu);
                if w.street.buildings.contains(x, z) || w.roadway.hit(x, z, 0.35).is_some() {
                    break;
                }
                // Two-scale organic patch clumping (1.55 m + 0.72 m): balanced multi-tuft coastal
                // grass & sedge islands separated by natural 0.8-1.6 m bare dark dirt corridors.
                let patch = 0.62 * verge_clump(x, z, 1.55) + 0.38 * verge_clump(x + 11.3, z - 7.7, 0.72);
                let keep_p = if patch > 0.36 { ((patch - 0.36) / 0.64 * 0.90 + 0.14).min(0.86) } else { 0.03 };
                if (unit(r) as f64) < keep_p {
                    // Sculptural coastal strap-blade anchor tussocks (agapanthus foliage: LOD_STRIP
                    // 14 m / 55 m + cascade-0 contact shadows) at the core of richer interior patches.
                    let placed_anchor = if let Some(sid) = strap_id {
                        if patch > 0.50 && du >= 1.25 && unit(r.rotate_left(19)) < 0.22 && clear_point(walk_y, x, z, &f, 0.58, 0.98) {
                            let scale = 0.52 + 0.24 * unit(r.rotate_left(23));
                            o.put(sid, Site::Crack, x, w.ground(x, z), z, grad_at(w, x, z), None, scale, 1.0);
                            // Ring each anchor tussock with 2 tight satellite grass tufts for organic volume.
                            if let Some(pid) = poa_id {
                                for m in 0..2u32 {
                                    let ang = unit(r.rotate_left(6 + m * 7)) as f64 * std::f64::consts::TAU;
                                    let rad = 0.30 + 0.22 * unit(r.rotate_left(12 + m * 5)) as f64;
                                    let (sx, sz) = (x + ang.cos() * rad, z + ang.sin() * rad);
                                    if clear_point(walk_y, sx, sz, &f, 0.32, 0.72) {
                                        let sscale = 0.92 + 0.55 * unit(r.rotate_left(17 + m * 3));
                                        o.put(pid, Site::Crack, sx, w.ground(sx, sz), sz, grad_at(w, sx, sz), None, sscale, 1.0);
                                    }
                                }
                            }
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !placed_anchor && clear_point(walk_y, x, z, &f, 0.32, 0.72) {
                        let id = pick(&grass_mix, unit(r.rotate_left(15)) as f64);
                        let sp = &table()[id];
                        let scale = if sp.id == "poa" {
                            // Prominent arching coastal grass tufts (~18-30 cm tall, 35-56 cm wide).
                            0.95 + 0.60 * unit(r.rotate_left(21))
                        } else if sp.id == "moss" {
                            1.80 + 1.00 * unit(r.rotate_left(21))
                        } else {
                            0.95 + 0.45 * unit(r.rotate_left(21))
                        };
                        let moss = sp.id == "moss";
                        let stretch = if moss { 1.35 + 0.80 * unit(r.rotate_left(25)) } else { 1.0 };
                        o.put(id, Site::Crack, x, w.ground(x, z), z, grad_at(w, x, z), None, scale, stretch);
                        // Cluster a companion grass tuft inside denser patches so clumps read as organic mounds.
                        if let Some(pid) = poa_id {
                            if patch > 0.50 && unit(r.rotate_left(28)) < 0.55 {
                                let ang = unit(r.rotate_left(11)) as f64 * std::f64::consts::TAU;
                                let rad = 0.25 + 0.18 * unit(r.rotate_left(14)) as f64;
                                let (sx, sz) = (x + ang.cos() * rad, z + ang.sin() * rad);
                                if clear_point(walk_y, sx, sz, &f, 0.32, 0.72) {
                                    let sscale = 0.88 + 0.52 * unit(r.rotate_left(26));
                                    o.put(pid, Site::Crack, sx, w.ground(sx, sz), sz, grad_at(w, sx, sz), None, sscale, 1.0);
                                }
                            }
                        }
                    }
                }
                du += FIELD_STEP_U;
            }
            s += FIELD_STEP_S;
        }
    }
}

// ------------------------------------------------------------------ `--caused-weeds`

/// The share of pavement covered by living weed, by position on the footway: Melander et
/// al. 2009, Weed Research 49:516-525 (doi:10.1111/j.1365-3180.2009.00713.x), Table 6,
/// 2006, five North European towns, town centres excluded (so downtown streets are an
/// assumption), 1 m x 1 m quadrats: the kerb edge, the middle, the
/// edge away from the road.
const COVER_KERB: f64 = 0.0115;
const COVER_MIDDLE: f64 = 0.0071;
const COVER_WALL: f64 = 0.0142;
/// Open soil of a vacant or brownfield parcel. The same paper's industrial-zone pavement
/// mean; NOT a measurement of vacant lots (bare soil surely carries more).
const COVER_VACANT: f64 = 0.035;
/// The paper's quadrat side (m): the width of an edge band.
const BAND_M: f64 = 1.0;
/// The most caused weeds one ribbon plants in one 32 m cell along its lines, and as many again on
/// vacant ground (the instance budget; a triangle-budget choice, not a measurement).
pub const CAUSED_PER_CELL: u32 = 192;
/// The OSM kinds (sf-lots-parks `greens`) that mark disused open ground.
const VACANT_KINDS: [&str; 2] = ["brownfield", "vacant_lot"];

/// The ground a plant of species `id` covers seen from above (m2): the mean over its
/// variants of the raster of its grown mesh, as the paper counts grid points on living
/// tissue.
fn cover_m2(id: usize) -> f64 {
    static C: OnceLock<Vec<OnceLock<f64>>> = OnceLock::new();
    let c = C.get_or_init(|| table().iter().map(|_| OnceLock::new()).collect());
    *c[id].get_or_init(|| {
        let sp = &table()[id];
        let total: f64 = (0..sp.variants).map(|v| projected_area(&super::grow(sp, v, 0))).sum();
        total / f64::from(sp.variants)
    })
}

/// The area of a mesh's shadow on the ground (m2), sampled every 3 mm.
pub(super) fn projected_area(m: &super::PlantMesh) -> f64 {
    const STEP: f64 = 0.003;
    let mut hit: HashSet<(i32, i32)> = HashSet::new();
    for t in m.i.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| {
            let p = m.v[t[k] as usize].pos;
            [f64::from(p[0]), f64::from(p[2])]
        });
        let d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if d.abs() < 1e-12 {
            continue;
        }
        let span = |k: usize| {
            let lo = a[k].min(b[k]).min(c[k]);
            let hi = a[k].max(b[k]).max(c[k]);
            (lo / STEP).floor() as i32..=(hi / STEP).floor() as i32
        };
        for i in span(0) {
            for j in span(1) {
                let (x, z) = ((f64::from(i) + 0.5) * STEP, (f64::from(j) + 0.5) * STEP);
                let u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (z - a[1])) / d;
                let v = ((b[0] - a[0]) * (z - a[1]) - (x - a[0]) * (b[1] - a[1])) / d;
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                    hit.insert((i, j));
                }
            }
        }
    }
    hit.len() as f64 * STEP * STEP
}

/// The weeds of this place: species ids with their weights, and their mean cover (m2).
struct Flora {
    mix: Vec<(usize, f64)>,
    mean_m2: f64,
    /// The walk's scoring pitch (m), the grid the sidewalk shader draws.
    pitch: Option<f64>,
}

fn flora_at(x: f64, z: f64) -> Option<Flora> {
    let s = eo_data::groundscale::scale();
    let (lat, lon) = eo_data::Frame::sf().unproject(x / s, z / s);
    let region = urban_flora::at(lat, lon)?;
    let mix = ids(region.weeds);
    let total: f64 = mix.iter().map(|m| m.1).sum();
    let mean_m2 = mix.iter().map(|m| m.1 * cover_m2(m.0)).sum::<f64>() / total.max(1e-9);
    let pitch = region.scoring.and_then(scoring_pitch);
    (mean_m2 > 0.0).then_some(Flora { mix, mean_m2, pitch })
}

/// The vacant and brownfield parcels (drawn plan), read once.
fn vacant() -> &'static [eo_landmarks::plaza::Area] {
    static V: OnceLock<Vec<eo_landmarks::plaza::Area>> = OnceLock::new();
    V.get_or_init(|| {
        let read = eo_data::DataPaths::discover().and_then(|p| eo_landmarks::plaza::load_areas(&p.repo_root));
        match read {
            Ok((greens, _)) => greens.into_iter().filter(|g| VACANT_KINDS.contains(&g.kind.as_str())).collect(),
            Err(e) => {
                eprintln!("ground plants: sf-lots-parks not read ({e:#}); no vacant-lot weeds");
                vec![]
            }
        }
    })
}

fn in_vacant(areas: &[eo_landmarks::plaza::Area], x: f64, z: f64) -> bool {
    areas.iter().any(|a| crate::roadway::point_in_ring(&a.polygon, x, z) && !a.holes.iter().any(|h| crate::roadway::point_in_ring(h, x, z)))
}

/// A region's scoring pitch (m), each looked up once.
fn scoring_pitch(key: &str) -> Option<f64> {
    static P: OnceLock<std::collections::HashMap<&'static str, f64>> = OnceLock::new();
    let all = P.get_or_init(|| match eo_data::CaStandards::bundled() {
        Ok(s) => urban_flora::REGIONS.iter().filter_map(|r| r.scoring).filter_map(|k| Some((k, s.metric(k).ok()?))).collect(),
        Err(_) => Default::default(),
    });
    all.get(key).copied()
}

/// The point moved onto the nearest joint of the walk's drawn scoring grid: along the
/// walk (`across` = false: whole pitches from the kerb line) or across it (whole pitches
/// of the street tile's own along coordinate, street_pbr.wgsl `wr_run`, as drawn with
/// `--street-pbr`). `nrm` is the walk's outward normal, `kd` the distance from the kerb line.
fn onto_joint(x: f64, z: f64, nrm: [f64; 2], kd: f64, pitch: f64, across: bool) -> (f64, f64) {
    if across {
        let t = eo_street::STREET_TILE_M;
        let tan = [-nrm[1], nrm[0]];
        let al = (x - (x / t).floor() * t) * tan[0] + (z - (z / t).floor() * t) * tan[1];
        let d = (al / pitch).round() * pitch - al;
        (x + d * tan[0], z + d * tan[1])
    } else {
        let d = (kd / pitch).round().max(1.0) * pitch - kd;
        (x + d * nrm[0], z + d * nrm[1])
    }
}

/// The gaps of a Poisson line of `rate` plants per metre over [a, b).
fn along_line(a: f64, b: f64, rate: f64, salt: u32, key: f64, mut f: impl FnMut(f64, u32)) {
    if !(rate > 0.0) {
        return;
    }
    let mut s = a;
    let mut n = 0u32;
    loop {
        let r = hash_pos(s + f64::from(n), key, salt);
        n += 1;
        s += (-(1.0 - f64::from(unit(r)) * 0.999).ln() / rate).max(0.05);
        if s >= b {
            break;
        }
        f(s, r.rotate_left(7));
    }
}

impl Out<'_> {
    /// One weed of the flora at a caused place, within the cell budget. The species is
    /// the list's own (no native-grass stand-in).
    fn weed(&mut self, flora: &Flora, r: u32, x: f64, y: f64, z: f64, tan: [f64; 2], grad: [f32; 2], budget: &mut std::collections::HashMap<(i64, i64), u32>) {
        let id = pick(&flora.mix, f64::from(unit(r.rotate_left(9))));
        let sp = &table()[id];
        let used = budget.entry(((x / 32.0).floor() as i64, (z / 32.0).floor() as i64)).or_insert(0);
        let c = cell_of(sp, x, z);
        if *used >= CAUSED_PER_CELL || !self.taken.insert((id as u16, c.0, c.1)) {
            return;
        }
        *used += 1;
        let (seed, jyaw, scale, lean, tint) = jitter(sp, x, z);
        // a moss in a joint lies along it.
        let yaw = if sp.id == "moss" { tan[0].atan2(tan[1]) as f32 } else { jyaw };
        self.push(GroundPlant { species: id as u16, site: Site::Crack, pos: [x, y, z], yaw, scale, lean, tint, grad, seed });
    }
}

/// Weeds where the map gives a cause, along both footways of a ribbon: the kerb's back
/// joint, the wall's foot, the fences' feet, the tree wells' edges, the walk's slab
/// joints, and vacant or brownfield ground within the verge's reach. Each line holds the
/// measured cover over one quadrat's width: plants per metre = cover x 1 m / plant cover.
/// The gutter is left bare (swept, and the survey gives it no figure).
fn caused(w: &PropsWorld, e: &Entry, basins: &[&Prop], o: &mut Out) {
    let Some(flora) = flora_at(e.points[0][0], e.points[0][1]) else { return };
    let per_m = |cover: f64| cover * BAND_M / flora.mean_m2;
    let curb = w.street.o.curb_top_width;
    let mut budget = std::collections::HashMap::new();
    let excluded = |x: f64, z: f64| {
        crate::embarcadero_props::in_ferry_plaza_exclusion(x, z)
            || crate::market_street_props::in_market_hardscape_exclusion(x, z)
            || crate::stockton_tunnel_props::in_stockton_hardscape_exclusion(x, z)
            || w.street.buildings.contains(x, z)
    };
    // on paving a weed may root in: not a road, a marking or a ramp, and not in a basin's soil.
    let joint_ok = |x: f64, z: f64| {
        !excluded(x, z)
            && !basins.iter().any(|b| in_basin(b, x, z, 0.0))
            && !w.street.paved_layers(x, z).iter().any(|(_, l)| matches!(l, eo_street::Layer::Carriageway | eo_street::Layer::Marking | eo_street::Layer::Ramp))
    };
    let (a, b) = (e.trim_start + 0.3, e.length - e.trim_end - 0.3);
    let yields = |k: usize, s: f64| e.in_yield_span(s) || e.walk_yield_spans[k].iter().any(|sp| s >= sp[0] && s <= sp[1]);
    for k in 0..2 {
        let walk = e.walks[k];
        if !(walk > 0.0) {
            continue;
        }
        let side = if k == 0 { 1.0 } else { -1.0 };
        let key = e.half + f64::from(k as u32) * 77.0 + e.points[0][0];
        // the kerb's back joint and the wall's foot.
        for line in 0..2u32 {
            let cover = if line == 0 { COVER_KERB } else { COVER_WALL };
            along_line(a, b, per_m(cover), 0xca05 + line, key, |s, r| {
                if yields(k, s) {
                    return;
                }
                // (a hand's breadth into the walk from the joint, out of it at the wall.)
                let u = if line == 0 {
                    e.half + curb + 0.02
                } else {
                    let Some(u) = facade(w, e, k, s) else { return };
                    u - 0.06
                };
                let (x, z, f) = at(e, s, side * u);
                if joint_ok(x, z) {
                    o.weed(&flora, r, x, w.ground(x, z), z, [f.tx, f.tz], crack_grad_at(w, x, z, f.tx, f.tz), &mut budget);
                }
            });
        }
        // the slab joints of the walk between the two edge bands.
        let middle = walk - 2.0 * BAND_M;
        if middle > 0.0 {
            along_line(a, b, COVER_MIDDLE * middle / flora.mean_m2, 0xca07, key, |s, r| {
                if yields(k, s) {
                    return;
                }
                let kd = BAND_M + middle * f64::from(unit(r.rotate_left(3)));
                let (x0, z0, f) = at(e, s, side * (e.half + kd));
                let (x, z) = flora.pitch.map_or((x0, z0), |pitch| onto_joint(x0, z0, [f.nx * side, f.nz * side], kd, pitch, r & 1 == 0));
                if joint_ok(x, z) && w.street.paved_layer_at(x, z) == Some(eo_street::Layer::Sidewalk) {
                    o.weed(&flora, r, x, w.ground(x, z), z, [f.tx, f.tz], crack_grad_at(w, x, z, f.tx, f.tz), &mut budget);
                }
            });
        }
    }
    // the tree wells' edges: the joint round each basin.
    for bs in basins {
        let (c, ax, az) = basin_frame(bs);
        let (hu, hv) = (0.5 * f64::from(bs.scale[0]) + 0.03, 0.5 * f64::from(bs.scale[2]) + 0.03);
        let round = 4.0 * (hu + hv);
        along_line(0.0, round, per_m(COVER_KERB), 0xca0b, c[0] + c[1], |d, r| {
            let (u, v, along) = if d < 2.0 * hu {
                (d - hu, -hv, ax)
            } else if d < 2.0 * hu + 2.0 * hv {
                (hu, d - 2.0 * hu - hv, az)
            } else if d < 4.0 * hu + 2.0 * hv {
                (hu - (d - 2.0 * hu - 2.0 * hv), hv, ax)
            } else {
                (-hu, hv - (d - 4.0 * hu - 2.0 * hv), az)
            };
            let (x, z) = (c[0] + ax[0] * u + az[0] * v, c[1] + ax[1] * u + az[1] * v);
            if joint_ok(x, z) {
                o.weed(&flora, r, x, w.ground(x, z), z, along, crack_grad_at(w, x, z, along[0], along[1]), &mut budget);
            }
        });
    }
    // the fences' feet (rear-yard fences measured from lidar, `--yard-detail`), both sides.
    for fence in crate::yards::fences() {
        let m = [0.5 * (fence.a[0] + fence.b[0]), 0.5 * (fence.a[1] + fence.b[1])];
        // a cheap box first: every ribbon asks every fence.
        if (m[0] - e.points[0][0]).abs().max((m[1] - e.points[0][1]).abs()) > e.length + 32.0 {
            continue;
        }
        let Some((s, off, lat)) = project(e, m[0], m[1]) else { continue };
        let k = usize::from(lat < 0.0);
        if s < a || s > b || lat.abs() < e.half + curb || off > e.half + e.walks[k] + VERGE_REACH_M {
            continue;
        }
        let (dx, dz) = (fence.b[0] - fence.a[0], fence.b[1] - fence.a[1]);
        let len = dx.hypot(dz);
        if len < 0.1 {
            continue;
        }
        let t = [dx / len, dz / len];
        for face in [-1.0f64, 1.0] {
            along_line(0.0, len, per_m(COVER_WALL), 0xca0c, m[0] * 3.0 + m[1] + face, |d, r| {
                let x = fence.a[0] + t[0] * d - t[1] * 0.06 * face;
                let z = fence.a[1] + t[1] * d + t[0] * 0.06 * face;
                if joint_ok(x, z) {
                    o.weed(&flora, r, x, w.ground(x, z), z, t, crack_grad_at(w, x, z, t[0], t[1]), &mut budget);
                }
            });
        }
    }
    // vacant and brownfield ground, last and on a budget of its own, so a lot takes no place
    // from the weeds of the lines.
    let areas = vacant();
    if areas.is_empty() {
        return;
    }
    let mut lots = std::collections::HashMap::new();
    let mut lot_cells = HashSet::new();
    for k in 0..2 {
        let walk = e.walks[k];
        if !(walk > 0.0) {
            continue;
        }
        let side = if k == 0 { 1.0 } else { -1.0 };
        // vacant and brownfield ground beyond the walk, on a 1 m world lattice (so two
        // ribbons reaching one cell plant the same weeds).
        let lot_rate = COVER_VACANT / flora.mean_m2;
        let mut s = a;
        while s < b {
            let mut du = 0.5;
            while du <= VERGE_REACH_M {
                let (px, pz, f) = at(e, s, side * (e.half + walk + du));
                du += 1.0;
                let cell = (px.floor() as i64, pz.floor() as i64);
                if !lot_cells.insert(cell) || !in_vacant(areas, px, pz) {
                    continue;
                }
                let r = hash_pos(cell.0 as f64, cell.1 as f64, 0xca09);
                let n = lot_rate.floor() as u32 + u32::from(f64::from(unit(r)) < lot_rate.fract());
                for q in 0..n.min(CAUSED_PER_CELL) {
                    let rq = hash_pos(cell.0 as f64 + f64::from(q), cell.1 as f64, 0xca0a);
                    let x = cell.0 as f64 + f64::from(unit(rq));
                    let z = cell.1 as f64 + f64::from(unit(rq.rotate_left(11)));
                    let soil = matches!(w.street.paved_layer_at(x, z), None | Some(eo_street::Layer::Verge | eo_street::Layer::Ground));
                    if soil && !excluded(x, z) && w.roadway.hit(x, z, 0.35).is_none() {
                        o.weed(&flora, rq, x, w.ground(x, z), z, [f.tx, f.tz], grad_at(w, x, z), &mut lots);
                    }
                }
            }
            s += 1.0;
        }
    }
}

/// Ivy patches on a share of the facade runs along both footways: the run's
/// facade probed every 1.5 m, a run of two or more probes (3 m) with ivy by
/// the run's place, its patches 1.2-3 m wide (each scaled 0.8-1.8) anchored at
/// the wall's foot, facing the street; three in ten ivy runs covered end to
/// end, the rest in patches with gaps.
fn ivy(w: &PropsWorld, e: &Entry, o: &mut Out) {
    let Some(id) = index("ivy") else { return };
    let sp = &table()[id];
    for k in 0..2 {
        if !(e.walks[k] > 0.0) {
            continue;
        }
        let side = if k == 0 { 1.0 } else { -1.0 };
        let (a, b) = (e.trim_start + 1.0, e.length - e.trim_end - 1.0);
        let mut runs: Vec<(f64, f64)> = vec![];
        let mut start: Option<f64> = None;
        let mut s = a;
        while s <= b {
            match (facade(w, e, k, s), start) {
                (Some(_), None) => start = Some(s),
                (None, Some(s0)) => {
                    runs.push((s0, s - 1.5));
                    start = None;
                }
                _ => {}
            }
            s += 1.5;
        }
        if let Some(s0) = start {
            runs.push((s0, b));
        }
        for (r0, r1) in runs {
            if r1 - r0 < 3.0 {
                continue;
            }
            let (x0, z0, _) = at(e, r0, side * (e.half + e.walks[k]));
            let h = hash_pos(x0, z0, 0x1717);
            if unit(h) >= IVY_SHARE {
                continue;
            }
            let full = unit(h.rotate_left(3)) < 0.3;
            let mut s = r0 + if full { 0.3 } else { 2.0 * unit(h.rotate_left(5)) as f64 };
            let mut q = 0u32;
            while s < r1 - 0.6 {
                q += 1;
                let rq = h.rotate_left(7 + q) ^ q.wrapping_mul(0x9e37_79b9);
                let scale = 0.8 + 0.7 * unit(rq) as f32;
                let wid = 0.5 * (sp.spread_m[0] + sp.spread_m[1]) as f64 * scale as f64;
                let sc = s + 0.5 * wid;
                let Some(u) = facade(w, e, k, sc.min(r1)) else { break };
                let (x, z, f) = at(e, sc.min(r1), side * (u - 0.02));
                if crate::embarcadero_props::in_ferry_plaza_exclusion(x, z) {
                    s += wid;
                    continue;
                }
                // the patch faces the street: its local +Z from the wall toward the kerb.
                let (vx, vz) = (-side * f.nx, -side * f.nz);
                let yaw = vx.atan2(vz) as f32;
                let up = (0.7 + 0.5 * unit(rq.rotate_left(9))) as f32;
                let c = cell_of(sp, x, z);
                if o.taken.insert((id as u16, c.0, c.1)) {
                    let (seed, _, _, _, tint) = jitter(sp, x, z);
                    o.push(GroundPlant { species: id as u16, site: Site::Ivy, pos: [x, w.ground(x, z) - 0.05, z], yaw, scale: [scale, scale * up, scale], lean: 0.0, tint, grad: [0.0; 2], seed });
                }
                s += wid * if full { 0.75 } else { 1.0 } + if full { 0.0 } else { 0.5 + 3.5 * unit(rq.rotate_left(13)) as f64 };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subway_ground_plants_clear_real_wells_and_their_lips_only_when_open() {
        let species = index("poa").unwrap();
        let mut plants = Vec::new();
        let place = |openings: &[Ring], x, z, plants: &mut Vec<GroundPlant>| {
            let mut out = Out { plants, openings, taken: HashSet::new() };
            out.put(species, Site::Crack, x, 0., z, [0.; 2], None, 1., 1.);
            assert_eq!(out.taken.len(), out.plants.len());
        };
        let rings = eo_landmarks::subway_deck::all_opening_rings().unwrap();
        assert!(rings.iter().any(|r| r.len() > 4), "exercise the rounded stairwell as well as the lift");
        for ring in rings {
            let n = ring.len() as f64;
            let x = ring.iter().map(|p| p[0]).sum::<f64>() / n;
            let z = ring.iter().map(|p| p[1]).sum::<f64>() / n;
            let cut = [Ring::new(ring, 0)];
            place(&cut, x, z, &mut plants);
            assert!(plants.is_empty(), "no root above a stair or lift");
            place(&[], x, z, &mut plants);
            assert_eq!(plants.len(), 1, "the same root survives without the cut");
            plants.clear();
        }
        // A diagonal well leaves the corners of its bounding box untouched.
        let cut = [Ring::new(vec![[0., 4.], [4., 0.], [8., 4.], [4., 8.]], 0)];
        place(&cut, 2., 1.99, &mut plants);
        assert!(plants.is_empty(), "the crown would overhang the lip");
        place(&cut, 0.2, 0.2, &mut plants);
        assert_eq!(plants.len(), 1, "plant outside the actual opening");
    }

    #[test]
    fn poor_pavement_grows_more_weeds() {
        assert!(pci_density(Some(100)) < pci_density(Some(60)) && pci_density(Some(60)) < pci_density(Some(15)));
        assert!((pci_density(Some(100)) - 0.6).abs() < 1e-9);
    }

    #[test]
    fn every_regions_scoring_grid_is_in_the_standards() {
        for key in urban_flora::REGIONS.iter().filter_map(|r| r.scoring) {
            assert!(scoring_pitch(key).is_some_and(|p| p > 0.1), "{key}");
        }
    }

    #[test]
    fn caused_weeds_snap_to_the_drawn_scoring_grid() {
        let (pitch, t) = (0.9144, eo_street::STREET_TILE_M);
        let n = [0.6, 0.8];
        let (x, z) = onto_joint(300.3, -77.7, n, 2.3, pitch, true);
        let al = (x - (x / t).floor() * t) * -n[1] + (z - (z / t).floor() * t) * n[0];
        assert!((al / pitch - (al / pitch).round()).abs() < 1e-9);
        assert!((x - 300.3).hypot(z + 77.7) <= 0.5 * pitch + 1e-9);
        // along the walk: kd becomes a whole number of pitches, never the kerb line.
        for kd in [0.2, 2.3] {
            let (x, z) = onto_joint(0.0, 0.0, n, kd, pitch, false);
            let after = kd + x * n[0] + z * n[1];
            assert!(after >= pitch - 1e-9 && (after / pitch - (after / pitch).round()).abs() < 1e-9);
        }
    }

    #[test]
    fn a_plants_cover_is_the_shadow_of_its_mesh_not_its_circle() {
        for name in urban_flora::all_species() {
            let id = index(name).unwrap_or_else(|| panic!("{name} is not in the species table"));
            let sp = &table()[id];
            let circle = std::f64::consts::PI / 4.0 * f64::from(sp.spread_m[1]).powi(2);
            let a = cover_m2(id);
            assert!(a > 1e-5 && a < 1.5 * circle, "{name}: {a} m2 against {circle}");
        }
    }

    #[test]
    fn caused_weeds_cook_their_species_only_when_asked() {
        let sow = index("sowthistle").unwrap();
        assert!(!species_used(BASIN).contains(&sow) && species_used(BASIN | CAUSED).contains(&sow));
    }

    #[test]
    fn a_weighted_pick_covers_its_weights() {
        let w = [(3usize, 1.0), (5, 3.0)];
        let n5 = (0..1000).filter(|i| pick(&w, *i as f64 / 1000.0) == 5).count();
        assert!((700..800).contains(&n5), "{n5}");
    }

    #[test]
    fn corridor_grass_cooks_litter_and_alyssum_and_restores_when_off() {
        let off_crack = eo_landmarks::ground_cover::with_corridor_grass(false, || species_used(CRACK));
        let on_crack = eo_landmarks::ground_cover::with_corridor_grass(true, || species_used(CRACK));
        let litter = index("litter").unwrap();
        assert!(!off_crack.contains(&litter), "baseline CRACK species_used unchanged when OFF");
        assert!(on_crack.contains(&litter), "corridor_grass ON cooks litter for vacant-parcel verges");

        let off_basin = eo_landmarks::ground_cover::with_corridor_grass(false, || species_used(BASIN));
        let on_basin = eo_landmarks::ground_cover::with_corridor_grass(true, || species_used(BASIN));
        let alyssum = index("alyssum").unwrap();
        assert!(!off_basin.contains(&alyssum), "baseline BASIN species_used unchanged when OFF");
        assert!(on_basin.contains(&alyssum), "corridor_grass ON cooks alyssum for corridor tree wells");
    }
}
