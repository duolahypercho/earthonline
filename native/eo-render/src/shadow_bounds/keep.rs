//! `--keep-sun-pages` (off by default): a static sun page stays through camera
//! motion while nothing that its depth depends on has changed. Needs
//! `--virtual-shadow-maps`; the processor's copy of the object and group tables
//! is made for it (no cap is applied without `--shadow-draw-bounds`).
//!
//! A static page's depth is what `bin_pages` accepts from cascade 0's list,
//! drawn through the page's view. It is kept only while all of these hold:
//!
//! * the view's matrix and copy step are bit for bit those it was drawn with.
//!   Rows x and y come from the light basis and the page's integer cell; the
//!   depth row is cascade 0's, which follows the camera in steps of 64 Depth16
//!   levels (`eo-look` `fit_cascades`), so a step redraws every page;
//! * the same depth pipeline (slope bias), light basis and source epoch, and no
//!   write or staged copy of objects, groups or far-layer residency since;
//! * every caster that meets the page's XY is surely inside or surely outside
//!   cascade 0's volume, as when drawn;
//! * no LOD radius of its group (nor its own distance cut) lies between then and
//!   now: the GPU's level for it cannot have changed, hysteresis included. This
//!   is checked for each slot on every view. A missed view retires that slot.
//!
//! Anything within the float slack of a plane or radius counts as changed.

use super::{Mat, Meets, ShadowBounds, BLOCK, VOLATILE_FRAMES, page_meets, sun_class};
use crate::GpuLodGroup;
use crate::scene::GpuObject;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static ASKED: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ASKED.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        AtomicBool::new(crate::facade::last_switch(&args, "--keep-sun-pages", "--no-keep-sun-pages"))
    })
}

pub fn accepts(arg: &str) -> bool {
    arg == "--keep-sun-pages" || arg == "--no-keep-sun-pages"
}

/// Whether the launch named the switch.
pub fn asked() -> bool {
    cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests (before the renderer is made).
pub fn set_asked(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// Lab toggle `keep_sun_pages`, where the copy exists.
pub fn on() -> bool {
    crate::lab::toggle_bool("keep_sun_pages", asked())
}

/// The camera and the radii the frame's LOD pass decides with.
#[derive(Clone, Copy, Default)]
pub struct View {
    pub eye: [f32; 3],
    pub kit: [f32; 4],
    pub street: [f32; 4],
    pub hlod: [f32; 2],
    /// `LM_NEAR_M` at the frame's reach (`lens_detail`), `LM_HYSTERESIS_M`.
    pub landmark: [f32; 2],
}

/// Where one caster stands: inside cascade 0, and which of its radii it is past.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Stand {
    inside: bool,
    past: u16,
}

struct Record {
    view: [u32; 17],
    sloped: bool,
    serial: u64,
    casters: Vec<(u32, Stand)>,
}

#[derive(Default)]
pub struct Keep {
    groups: Vec<GpuLodGroup>,
    /// the group table's staged copies not yet submitted, oldest first.
    in_flight: Vec<(u64, Vec<u8>)>,
    /// bumped by everything that can change a table or that was not watched.
    pub(super) serial: u64,
    view: View,
    checked: u8,
    records: [Option<Record>; 8],
}

/// `d` against the radii: a bit per radius passed; None when too near one to say.
fn past(d: f32, radii: &[f32], bit: &mut u32, out: &mut u16) -> Option<()> {
    for &r in radii {
        if !((d - r).abs() > 0.05 + 4e-6 * (d.abs() + r.abs())) {
            return None;
        }
        *out |= u16::from(d > r) << *bit;
        *bit += 1;
    }
    Some(())
}

/// The positive-vertex test, told apart from its rounding.
fn surely_inside(o: &GpuObject, planes: &[[f32; 4]]) -> Option<bool> {
    let mut doubt = false;
    for p in planes {
        let (mut far, mut size) = (p[3], p[3].abs());
        for k in 0..3 {
            let (a, b) = (p[k] * o.min[k], p[k] * o.max[k]);
            far += a.max(b);
            size += a.abs().max(b.abs());
        }
        let slack = 1e-4 * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() + 1e-6 * size;
        if far < -slack {
            return Some(false);
        }
        doubt |= !(far > slack);
    }
    (!doubt).then_some(true)
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
}

#[test]
fn terrain_crossing_the_grid_boundary_invalidates_retained_depth() {
    let mut tile = GpuObject::new(crate::scene::ObjectKind::Terrain, [-1.; 3], [1.; 3], 0, 24, 0);
    tile.lod_role = crate::scene::LOD_TERRAIN;
    tile.far_first_index = 24;
    tile.far_index_count = 6;
    let mut keep = Keep::default();
    let planes = [[0., 0., 1., 10.]; 6];
    keep.view.eye[0] = crate::TERRAIN_LOD_DISTANCE_M;
    let near = keep.stand(&tile, &planes).unwrap();
    keep.view.eye[0] += 1.;
    assert!(keep.stand(&tile, &planes).is_none());
    keep.view.eye[0] += 1.;
    assert_ne!(keep.stand(&tile, &planes).unwrap(), near);
}

impl Keep {
    fn stand(&self, o: &GpuObject, planes: &[[f32; 4]]) -> Option<Stand> {
        let v = &self.view;
        let inside = surely_inside(o, planes)?;
        let (mut out, mut bit) = (0u16, 0);
        match o.lod_role {
            // the casters that read a group's state (cull.wgsl `lod`)
            1 | 2 | 4..=11 => {
                let g = self.groups.get(o.lod_group as usize)?;
                let d = (distance(v.eye, g.center) - g.radius).max(0.0);
                match g.kind {
                    1 => past(d, &v.kit, &mut bit, &mut out)?,
                    2 => past(d, &v.street, &mut bit, &mut out)?,
                    5 => {
                        past(d, &v.street[..2], &mut bit, &mut out)?;
                        past((distance(v.eye, g.center) - 105.0).max(0.0), &v.street[2..], &mut bit, &mut out)?;
                    }
                    3 => {
                        let half = [g.radius, f32::from_bits(g.ready), f32::from_bits(g.level)];
                        let q: [f32; 3] = std::array::from_fn(|k| ((v.eye[k] - g.center[k]).abs() - half[k]).max(0.0));
                        let [near, h] = v.landmark;
                        past(distance(q, [0.0; 3]), &[near - h, near + h], &mut bit, &mut out)?;
                    }
                    6 => past(d, &[f32::from_bits(g.ready) - 16.0, f32::from_bits(g.ready) + 16.0], &mut bit, &mut out)?,
                    _ => past(d, &v.hlod, &mut bit, &mut out)?,
                }
            }
            // the cull's own distance cuts
            3 | 12 | 15 => {
                let at: [f32; 3] = std::array::from_fn(|k| v.eye[k].clamp(o.min[k], o.max[k]));
                let cut = match o.lod_role {
                    3 => crate::TERRAIN_LOD_DISTANCE_M,
                    12 => 120.0,
                    _ => o.far_first_index as f32,
                };
                if cut > 0.0 {
                    past(distance(v.eye, at), &[cut], &mut bit, &mut out)?;
                }
            }
            _ => {}
        }
        Some(Stand { inside, past: out })
    }
}

impl ShadowBounds {
    /// The group table as made; then every write of it.
    pub fn set_groups(&mut self, groups: &[GpuLodGroup]) {
        self.keep.groups = groups.to_vec();
        self.keep.serial += 1;
    }

    pub fn write_groups(&mut self, offset: u64, data: &[u8]) {
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut self.keep.groups);
        let start = (offset as usize).min(bytes.len());
        let end = start.saturating_add(data.len()).min(bytes.len());
        bytes[start..end].copy_from_slice(&data[..end - start]);
        self.keep.serial += 1;
    }

    /// A staged copy of groups: taken now, and again when it lands (as objects are).
    pub fn staged_groups(&mut self, offset: u64, data: &[u8]) {
        self.write_groups(offset, data);
        self.keep.in_flight.push((offset, data.to_vec()));
    }

    pub fn landed_groups(&mut self, offset: u64, len: usize, void: bool) {
        if let Some(at) = self.keep.in_flight.iter().position(|(o, d)| *o == offset && d.len() == len) {
            let (_, data) = self.keep.in_flight.remove(at);
            if !void {
                self.write_groups(offset, &data);
            }
        }
        self.keep.serial += 1;
    }

    /// A group can cross a hysteresis boundary and return to the same
    /// distance with different geometry. Only slots checked or redrawn
    /// for the previous view can establish an uninterrupted history.
    pub fn set_view(&mut self, view: View) {
        for (slot, record) in self.keep.records.iter_mut().enumerate() {
            if self.keep.checked & (1 << slot) == 0 {
                *record = None;
            }
        }
        self.keep.checked = 0;
        self.keep.view = view;
    }

    /// Whether slot `slot`'s static depth, drawn earlier, is what a redraw would give.
    pub fn page_unchanged(&mut self, slot: usize, view: [u32; 17], sloped: bool, planes: &[[f32; 4]]) -> bool {
        let k = &self.keep;
        let unchanged = k.records[slot].as_ref().is_some_and(|r| {
            r.view == view && r.sloped == sloped && r.serial == k.serial && r.casters.iter().all(|&(i, was)| k.stand(&self.objects[i as usize], planes) == Some(was))
        });
        if unchanged {
            self.keep.checked |= 1 << slot;
        }
        unchanged
    }

    /// Slot `slot` is being drawn anew: note what it is drawn from.
    pub fn page_drawn(&mut self, slot: usize, view: [u32; 17], sloped: bool, planes: &[[f32; 4]]) {
        self.keep.checked |= 1 << slot;
        let m: Mat = std::array::from_fn(|c| std::array::from_fn(|r| f32::from_bits(view[4 * c + r])));
        let mut casters = Vec::new();
        let mut sure = self.keep.in_flight.is_empty();
        'blocks: for b in 0..self.blocks.len() {
            if self.blocks[b].dirty {
                self.rebuild(b);
            }
            let k = &self.blocks[b];
            let volatile = k.pending > 0 || self.frame.wrapping_sub(k.written) < VOLATILE_FRAMES;
            if !volatile && !k.odd && (k.sun[0] == 0 || page_meets(k.sun_box.min, k.sun_box.max, &m) == Meets::No) {
                continue;
            }
            for (i, o) in self.slots(b).iter().enumerate() {
                if sun_class(o).is_none_or(|c| c.cascades & 1 == 0) || page_meets(o.min, o.max, &m) == Meets::No {
                    continue;
                }
                let Some(stand) = self.keep.stand(o, planes).filter(|_| !volatile && !k.odd) else {
                    sure = false;
                    break 'blocks;
                };
                casters.push(((b * BLOCK + i) as u32, stand));
            }
        }
        self.keep.records[slot] = sure.then(|| Record { view, sloped, serial: self.keep.serial, casters });
    }

    pub fn forget_pages(&mut self) {
        self.keep.records = Default::default();
    }
}

/// Report the same submission as virtual_shadow_maps. The retained page
/// policy governs camera motion. Even a fixed-view plan can reuse static
/// pages, so count the actual table separately from that policy.
pub(crate) fn retention_status(
    pages: &serde_json::Value,
    asked: bool,
    requested: bool,
    available: bool,
    keep_across_views: bool,
) -> serde_json::Value {
    let table = match pages["layout"].as_str() {
        Some("clipmap") => &pages["clipmap_table"],
        Some("two_level") => &pages["c0_table"],
        _ => &serde_json::Value::Null,
    };
    let current = pages["active"] == true && table.is_object();
    let active = current && keep_across_views && available;
    let fallback = if active {
        None
    } else if !requested {
        Some("disabled")
    } else if pages["active"] != true {
        match pages["fallback_reason"].as_str() {
            Some("disabled") => Some("virtual_shadow_maps_disabled"),
            reason => reason.or(Some("no_active_pages")),
        }
    } else if !available {
        Some("caster_bounds_unavailable")
    } else if !current {
        Some("awaiting_page_table")
    } else {
        Some("awaiting_view_update")
    };
    let last = |key: &str| if current { pages[key].as_u64().unwrap_or(0) } else { 0 };
    let totals = &pages["totals"];
    serde_json::json!({
        "asked": asked, "requested": requested, "active": active,
        "fallback_reason": fallback, "current_table": current,
        "kept_last_frame": last("static_reuse"),
        "redrawn_last_frame": last("static_redraws"),
        "kept_total": totals["static_reuse"].as_u64().unwrap_or(0),
        "redrawn_total": totals["static_redraws"].as_u64().unwrap_or(0),
        "scope": "Active means reuse across camera motion. Counts cover all static pages, including fixed views."
    })
}

impl crate::Renderer {
    /// The lab's status row. The editor already has the full snapshot.
    pub fn keep_sun_pages_status(&self) -> serde_json::Value {
        self.virtual_shadow_stats()["retention"].take()
    }
}

#[cfg(test)]
#[path = "keep_tests.rs"]
mod tests;
