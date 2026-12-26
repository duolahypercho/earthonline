//! The street world on disk: a warm launch reads the world `from_plan` built
//! for the same inputs instead of building it again (about 9 s on the whole
//! city, 7 of them fitting the driveways' aprons and 1 the roadbed caps).
//!
//! What is cached is everything `StreetWorld::from_plan` computes: the plan as
//! it leaves the build (landings connected, kerbs fitted), each run's stations
//! and datums, the markings, the tile index, the corridor grids, the openings,
//! the pavement overlaps, the aprons, the roadbed caps and the optional parts
//! (tapers, bike lanes, mid-block crossings, brick walks, car parks, kerb
//! stalls). Not cached: the inputs handed in (the options, the street city,
//! the terrain, the building footprints), the tile caches (read empty; they
//! fill as tiles are asked for), and what a host sets later (shore, cuts,
//! water, openings).
//!
//! Two builds of the same inputs differ in one place, which the cache keeps
//! as its build left it: `index_paving_owners` lists a tile's owners in the
//! order of the tile map's hash, and its one reader sorts them.
//!
//! The key (`key`) is a digest of every input the build reads: the options,
//! the street city and the plan by value, the terrain's heights and the
//! building footprints by value, the crate's switches, the data files the
//! build reads at run time (the standards tables, the bike network, the
//! street survey, the parking census, the car parks), and the code the build
//! can run (`STREET_WORLD_SOURCE_HASH`, build.rs: this crate, eo-data,
//! eo-streetscape, the standards, and what they compile in). A change
//! elsewhere leaves the key as it was. One file per key,
//! `<cache>/street-world/<key>.bin`, written to a temporary name and renamed.
//! A missing, unreadable, corrupt, truncated or old-format entry is built
//! again, as without the cache.

use crate::{BuildingIndex, MidCrossing, Plan, StreetCity, StreetOptions, StreetWorld, Terrain, TileRefs};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The entry's layout: bump when the encoding (not the world) changes.
pub const FORMAT: &str = "eo-street-world-v1";
const MAGIC: &[u8; 8] = b"EOSTWD01";
/// The cache folder's stage name.
pub const STAGE: &str = "street-world";
/// Digest of the code and compiled-in data the build can run (build.rs).
pub const STREET_WORLD_SOURCE_HASH: &str = env!("STREET_WORLD_SOURCE_HASH");

/// The data files the build reads at run time from `public/data/sf`
/// (`--bikeways`, the mid-block crossings, the kerb stalls, the car parks, the
/// driveway cuts and the parking survey); with the standards tables in
/// `scripts/world-data/sources`, their bytes are part of the key.
const RUNTIME_SF_FILES: &[&str] = &[
    eo_data::bikeways::FILE,
    eo_data::street_survey::FILE,
    eo_data::parking_census::FILE,
    "sf-lot-survey.json.gz",
    "sf-lots-parks.json.gz",
    "sf-garages.json.gz",
    "golden-gate-park-widths.json.gz",
];

// ---------------------------------------------------------------------------
// the encoding
// ---------------------------------------------------------------------------

/// A value written to and read from the cache, bit for bit (floats by their
/// bits, NaN included).
pub trait Codec: Sized {
    fn put(&self, w: &mut Vec<u8>);
    fn get(r: &mut Reader<'_>) -> Option<Self>;
}

/// Reads an entry; every read is checked, so a short or corrupt entry reads as None.
pub struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.b.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }
    fn bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }
    /// A length: never more than the bytes left (every element takes at least one).
    fn len(&mut self) -> Option<usize> {
        let n = usize::try_from(u64::get(self)?).ok()?;
        (n <= self.b.len() - self.pos).then_some(n)
    }
    pub fn at_end(&self) -> bool {
        self.pos == self.b.len()
    }
}

macro_rules! codec_num {
    ($($t:ty),*) => {$(
        impl Codec for $t {
            fn put(&self, w: &mut Vec<u8>) {
                w.extend_from_slice(&self.to_le_bytes());
            }
            fn get(r: &mut Reader<'_>) -> Option<Self> {
                Some(<$t>::from_le_bytes(r.bytes()?))
            }
        }
    )*};
}
codec_num!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

impl Codec for usize {
    fn put(&self, w: &mut Vec<u8>) {
        (*self as u64).put(w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        usize::try_from(u64::get(r)?).ok()
    }
}

impl Codec for bool {
    fn put(&self, w: &mut Vec<u8>) {
        w.push(*self as u8);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        match u8::get(r)? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
}

impl Codec for String {
    fn put(&self, w: &mut Vec<u8>) {
        self.len().put(w);
        w.extend_from_slice(self.as_bytes());
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        let n = r.len()?;
        String::from_utf8(r.take(n)?.to_vec()).ok()
    }
}

/// A marking's role (`paint::Line::role`): one of the build's literals, read
/// back as the same text (each distinct role is kept once for the process).
impl Codec for &'static str {
    fn put(&self, w: &mut Vec<u8>) {
        self.len().put(w);
        w.extend_from_slice(self.as_bytes());
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        static ROLES: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
        let n = r.len()?;
        let s = std::str::from_utf8(r.take(n)?).ok()?;
        let mut roles = ROLES.lock().unwrap_or_else(|e| e.into_inner());
        let roles = roles.get_or_insert_with(HashSet::new);
        if let Some(&known) = roles.get(s) {
            return Some(known);
        }
        let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
        roles.insert(leaked);
        Some(leaked)
    }
}

impl<T: Codec> Codec for Vec<T> {
    fn put(&self, w: &mut Vec<u8>) {
        self.len().put(w);
        for v in self {
            v.put(w);
        }
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        let n = r.len()?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(T::get(r)?);
        }
        Some(out)
    }
}

impl<T: Codec, const N: usize> Codec for [T; N] {
    fn put(&self, w: &mut Vec<u8>) {
        for v in self {
            v.put(w);
        }
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        let parts: [Option<T>; N] = std::array::from_fn(|_| T::get(r));
        if parts.iter().any(Option::is_none) {
            return None;
        }
        Some(parts.map(|v| v.unwrap()))
    }
}

impl<T: Codec> Codec for Option<T> {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            None => w.push(0),
            Some(v) => {
                w.push(1);
                v.put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        match u8::get(r)? {
            0 => Some(None),
            1 => Some(Some(T::get(r)?)),
            _ => None,
        }
    }
}

impl<T: Codec> Codec for Box<T> {
    fn put(&self, w: &mut Vec<u8>) {
        (**self).put(w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        T::get(r).map(Box::new)
    }
}

impl<T: Codec> Codec for Arc<T> {
    fn put(&self, w: &mut Vec<u8>) {
        (**self).put(w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        T::get(r).map(Arc::new)
    }
}

macro_rules! codec_tuple {
    ($($n:tt $t:ident),+) => {
        impl<$($t: Codec),+> Codec for ($($t,)+) {
            fn put(&self, w: &mut Vec<u8>) {
                $(self.$n.put(w);)+
            }
            fn get(r: &mut Reader<'_>) -> Option<Self> {
                Some(($($t::get(r)?,)+))
            }
        }
    };
}
codec_tuple!(0 A, 1 B);
codec_tuple!(0 A, 1 B, 2 C);
codec_tuple!(0 A, 1 B, 2 C, 3 D);

/// Maps and sets are written in key order, so equal maps write equal bytes.
impl<K: Codec + Ord + Hash, V: Codec> Codec for HashMap<K, V> {
    fn put(&self, w: &mut Vec<u8>) {
        let mut e: Vec<_> = self.iter().collect();
        e.sort_unstable_by(|a, b| a.0.cmp(b.0));
        e.len().put(w);
        for (k, v) in e {
            k.put(w);
            v.put(w);
        }
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        let n = r.len()?;
        let mut out = HashMap::with_capacity(n);
        for _ in 0..n {
            let k = K::get(r)?;
            out.insert(k, V::get(r)?);
        }
        (out.len() == n).then_some(out)
    }
}

impl<K: Codec + Ord + Hash> Codec for HashSet<K> {
    fn put(&self, w: &mut Vec<u8>) {
        let mut e: Vec<_> = self.iter().collect();
        e.sort_unstable();
        e.len().put(w);
        for k in e {
            k.put(w);
        }
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        let n = r.len()?;
        let mut out = HashSet::with_capacity(n);
        for _ in 0..n {
            out.insert(K::get(r)?);
        }
        (out.len() == n).then_some(out)
    }
}

impl<K: Codec + Ord, V: Codec> Codec for BTreeMap<K, V> {
    fn put(&self, w: &mut Vec<u8>) {
        self.len().put(w);
        for (k, v) in self {
            k.put(w);
            v.put(w);
        }
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        let n = r.len()?;
        let mut out = BTreeMap::new();
        for _ in 0..n {
            let k = K::get(r)?;
            out.insert(k, V::get(r)?);
        }
        (out.len() == n).then_some(out)
    }
}

/// `Codec` for a struct, field by field. Both directions name every field
/// (the write destructures, the read builds), so a field added to the struct
/// and not here does not compile. Invoked beside a struct whose fields are private.
macro_rules! codec_struct {
    ($t:ty { $($f:ident),* $(,)? }) => {
        impl $crate::world_cache::Codec for $t {
            fn put(&self, w: &mut Vec<u8>) {
                let Self { $($f),* } = self;
                $($crate::world_cache::Codec::put($f, w);)*
            }
            fn get(r: &mut $crate::world_cache::Reader<'_>) -> Option<Self> {
                Some(Self { $($f: $crate::world_cache::Codec::get(r)?),* })
            }
        }
    };
}
pub(crate) use codec_struct;

/// `Codec` for an enum of unit variants, by the variant's place in the list
/// (every variant must be listed: the write's match is exhaustive).
macro_rules! codec_unit_enum {
    ($t:ty { $($v:ident),* $(,)? }) => {
        impl Codec for $t {
            fn put(&self, w: &mut Vec<u8>) {
                match self { $(<$t>::$v)|* => {} }
                let mut i = 0u8;
                $(
                    if matches!(self, <$t>::$v) {
                        w.push(i);
                        return;
                    }
                    i += 1;
                )*
                let _ = i;
            }
            fn get(r: &mut Reader<'_>) -> Option<Self> {
                let b = u8::get(r)?;
                let mut i = 0u8;
                $(
                    if b == i {
                        return Some(<$t>::$v);
                    }
                    i += 1;
                )*
                let _ = i;
                None
            }
        }
    };
}

// the plan
codec_struct!(crate::plan::Frame { s, x, z, nx, nz, miter, tx, tz });
codec_struct!(crate::plan::RampWin { lo, hi, flare_lo, flare_hi, node, at_start });
codec_struct!(crate::plan::Entry {
    id, pieces, road, points, cum, length, half, walks, trim_start, trim_end, marking_trim_start, marking_trim_end, class_rank, highway, lanes, oneway,
    approach_start, approach_end, mouth_start_m, mouth_end_m, kerb_ramps, yield_spans, driveway_owners, driveway_cuts, walk_yield_spans, structure_leg,
    structure_ends, landings, structure_ramps, site_frontage_spans, bus_zone_spans,
});
codec_struct!(crate::plan::Approach {
    entry, at_start, u, angle, half, run_length, mouth_length, width_ccw, width_cw, oneway, flows_toward, trim, class_rank, crossing_painted,
    paint_reach, crossing_ramps, merge_trim,
});
codec_struct!(crate::plan::Corner { centre, radius, ta, tb, d_a, d_b, corner, sweep, bisector });
codec_struct!(crate::plan::CurbStation { x, z, out, scale, walk, ang, mouth });
codec_struct!(crate::plan::CornerPath { stations, ramps, a, b });
codec_struct!(crate::plan::Node { id, key, position, signal, inferred, approaches, corners, paths, earns_paint, band_depth, max_class_rank });
codec_struct!(Plan { entries, nodes });
codec_struct!(crate::joins::Rise { to, grade });
// the runs' construction and markings
codec_struct!(crate::mesh::EntryGeom {
    shared_ends, driveways, stations, datums, keep, dep, lo, hi, seam_gore_lo, seam_gore_hi, seamed, face_lo, face_hi, walk_w, walk_y,
});
codec_unit_enum!(crate::paint::Paint { White, Yellow, Green, Red, None });
codec_struct!(crate::paint::Line { role, u, width, dashed, paint, direction, side });
codec_struct!(TileRefs { spans, nodes });
// the optional parts
codec_struct!(MidCrossing { s, depth, kind });
codec_struct!(crate::bikeway::BikeStyle { cnn, class, two_way, green, island, posts });
codec_struct!(crate::bikeway::BikeDims {
    symbol_len, arrow_len, symbol_gap, line_width, buffer_chevrons_from, chevron_spacing, centre_segment, centre_gap, post_height, post_width, green,
});
codec_unit_enum!(eo_data::parking_census::MeterUse {
    General, CommercialLoading, Motorcycle, ShortTerm, SixWheelLoading, Accessible, BoatTrailer, TourBus, PassengerLoading, Unknown,
});
codec_struct!(crate::kerb_stalls::KerbStall { s0, s1, use_ });
codec_struct!(crate::kerb_stalls::StallDims { interior, end, desirable, lane, line, arm });
codec_unit_enum!(crate::lots::StallKind { Regular, Accessible, Van });
codec_struct!(crate::lots::Stall { corners, centre, inward, kind });
codec_struct!(crate::lots::Aisle { a, b, width, one_way });
codec_struct!(eo_data::standards::AccessibleCount { accessible, van });
codec_struct!(crate::lots::LotLayout { stalls, access_aisles, angle, hatch_spacing, required, aisles });
// the street city (for the key)
codec_struct!(crate::city::Lane { dir, role, width, lateral, motor });
codec_struct!(crate::city::Segment {
    key, id, street_name, street_id, highway, width, lanes, oneway, sidewalk_w, sidewalk_left, sidewalk_right, points, separated, lane_layout, parking,
    cycle, cycle_kerbside, cycle_buffer, shoulder, median, street_type, maxspeed_kmh, maxspeed, right_of_way, pedestrian_eligible,
});
codec_struct!(crate::city::Intersection { id, k, x, z, sig });
codec_struct!(StreetCity { segments, intersections, crossings, crossing_nodes, continental });

/// The inputs `from_plan` takes and keeps (not cached: handed in again).
pub type Inputs = (StreetOptions, StreetCity, Terrain, BuildingIndex);

/// `encode` and `decode` from one list of `StreetWorld`'s fields: the
/// computed ones (cached, in this order), the inputs (handed in), and the
/// ones a fresh world starts with (with their initial values, as `from_plan`
/// leaves them). The write destructures and the read builds the whole
/// struct, so a field added to `StreetWorld` and not here does not compile.
macro_rules! world_fields {
    (cached { $($f:ident),* $(,)? } inputs { $($i:ident),* $(,)? } fresh { $($n:ident: $init:expr),* $(,)? }) => {
        /// The world's computed state, field by field.
        fn encode(w: &StreetWorld) -> Vec<u8> {
            let StreetWorld { $($f,)* $($i: _,)* $($n: _,)* } = w;
            let mut b = Vec::with_capacity(256 << 20);
            $(Codec::put($f, &mut b);)*
            b
        }

        /// The world `encode` wrote, on the inputs (taken only once the
        /// bytes have read whole; None, and the inputs left, otherwise).
        fn decode(bytes: &[u8], inputs: &mut Option<Inputs>) -> Option<StreetWorld> {
            let r = &mut Reader::new(bytes);
            $(let $f = Codec::get(r)?;)*
            if !r.at_end() {
                return None;
            }
            let ($($i,)*) = inputs.take()?;
            Some(StreetWorld { $($f,)* $($i,)* $($n: $init,)* })
        }
    };
}

world_fields! {
    cached {
        plan, geoms, lines, tiles, road_cells, road_pieces, promenade_cells, promenade_pieces, node_cells, corner_bounds,
        ramp_running_slope_max, bank_step_m, bank_reach_m, road_openings, driveway_openings, divided_carriageways,
        pavement_overlap, apron, surveyed_junction, roadbed_caps, paving_owners, joints, build_ms, rises_ok, pads,
        tapers, bikeways, bike_dims, midblock, brick_walks, lots, kerb_stalls, stall_dims,
    }
    inputs { o, city, terrain, buildings }
    fresh {
        surface_cache: crate::tile_cache::TileCache::new(crate::SURFACE_CACHE_BYTES),
        mesh_cache: crate::tile_cache::TileCache::new(crate::MESH_CACHE_BYTES),
        ground_openings: std::sync::OnceLock::new(),
        paving_cache: crate::tile_cache::TileCache::new(crate::PAVING_CACHE_BYTES),
        drawn_cache: crate::tile_cache::TileCache::new(crate::DRAWN_CACHE_BYTES),
        overlay_cache: crate::tile_cache::TileCache::new(crate::OVERLAY_CACHE_BYTES),
        shore_press: std::sync::OnceLock::new(),
        ground_cut: std::sync::OnceLock::new(),
        ground_water: std::sync::OnceLock::new(),
        node_hulls: std::sync::OnceLock::new(),
        separated_mouths: std::sync::OnceLock::new(),
        default_surface_parent: None,
        streetscape_topology: Mutex::new(None),
        streetscape_topology_build_lock: Mutex::new(()),
        streetscape_cache: crate::tile_cache::TileCache::new(crate::STREETSCAPE_CACHE_BYTES),
        streetscape_inflight: Mutex::new(HashMap::new()),
        streetscape_paved_separated: std::sync::OnceLock::new(),
        streetscape_grade_global: Mutex::new(None),
        streetscape_poi: std::sync::OnceLock::new(),
        streetscape_paving_overlay: std::sync::OnceLock::new(),
        switchback_tile_candidates: Mutex::new(HashMap::new()),
        site_openings: std::sync::RwLock::new(None),
        fillmore_bridge_deck: None,
    }
}

// ---------------------------------------------------------------------------
// the key
// ---------------------------------------------------------------------------

/// The crate's process-wide switches the build reads (through their getters,
/// directly or through `StreetOptions::load`), by name. `every_switch_is_in_the_key`
/// checks the list against the switches the sources declare.
fn switches() -> Vec<(&'static str, bool)> {
    use crate::{grounding, ground, mesh, options, plan, seams, street_dress};
    vec![
        ("WALL_COPING", mesh::wall_coping()),
        ("JUNCTION_GROUND", mesh::junction_ground()),
        ("EDGE_BEVEL", mesh::edge_bevel_enabled()),
        ("STREET_DRESS", street_dress::street_dress()),
        ("GARAGE_APRONS", street_dress::garage_aprons()),
        ("MATERIAL_INLETS", crate::inlets::material_inlets()),
        ("WALK_YIELD_STRICT", plan::walk_yield_strict()),
        ("ON(ground)", ground::street_ground_on()),
        ("ISLANDS", ground::street_islands()),
        ("CUT_SLOPES", ground::cut_slopes()),
        ("FRONT_WALK_FLOOR", grounding::front_walk_floor()),
        ("FRONT_YARDS", grounding::front_yards()),
        ("GROUND_LEVEL", grounding::ground_level()),
        ("ON(grounding)", grounding::hillside_grounding_enabled()),
        ("ROAD_SEAMS", seams::road_seams()),
        ("URBAN_CURB_EDGES", options::urban_curb_edges()),
        ("MARKET_BRICK", options::market_brick()),
        ("SF_STREET_PROFILES", options::sf_street_profiles()),
        ("PAVEMENT_DISTRESS", options::pavement_distress()),
        ("STREETSCAPE", options::streetscape()),
        // (`--streetscape-far-lod`) read by the far and coarse levels and the far-surface view, not
        // by the build: keyed all the same (with it on, the world is built again, not shared)
        ("STREETSCAPE_FAR_LOD", options::streetscape_far_lod()),
        ("SIDEWALK_BLEND", options::sidewalk_blend()),
        ("SURVEYED_FRONTAGES", options::surveyed_frontages()),
        ("BIKE_SEPARATORS", options::bike_separators()),
        ("DRIVEWAY_CUTS", options::driveway_cuts()),
        ("REAL_PAVING", options::real_paving()),
        ("SWITCHBACK_STREETS", options::switchback_streets()),
        ("REAL_SWITCHBACKS", options::real_switchbacks()),
        ("SURVEY_PARKING", options::survey_parking()),
        ("MIDBLOCK", options::midblock()),
        ("LOT_SURFACE", options::lot_surface()),
        ("LOT_OIL", options::lot_oil()),
        ("KERB_STALLS", options::kerb_stalls()),
        ("BIKEWAYS", options::bikeways()),
        ("BIKE_LANE_GREEN", options::bike_lane_green()),
        ("TAPERS", options::tapers()),
        ("PAD_CAP_HULL", options::pad_cap_hull()),
        ("STREETSCAPE_LEVEL_SECTIONS", options::streetscape_level_sections()),
        ("STREETSCAPE_CLOSE_KERBS", options::streetscape_close_kerbs()),
        ("STREETSCAPE_APRON_OWNERSHIP", options::streetscape_apron_ownership()),
        ("STREETSCAPE_VERGE_BANKS", options::streetscape_verge_banks()),
        ("STREETSCAPE_PAINT_OVER", options::streetscape_paint_over()),
        ("FAR_WALK_YIELD", options::far_walk_yield()),
        // (`--one-ground`, eo-data `one_ground`) the street datum, the carpet's cap and the
        // street ground's hold (its lifts are in the options too)
        ("ONE_GROUND", eo_data::one_ground::on()),
        // (`--street-relief`) the ground behind a walk cut into a hill: measured, not the
        // inferred slope (with the one ground; the measured data's id is keyed in `key`)
        ("STREET_RELIEF", ground::street_relief()),
    ]
}

/// Feeds a hasher in pieces (the inputs run to hundreds of MB encoded).
struct Feed {
    h: std::collections::hash_map::DefaultHasher,
    buf: Vec<u8>,
}

impl Feed {
    fn new() -> Self {
        Self { h: Default::default(), buf: Vec::with_capacity(2 << 20) }
    }
    fn put<T: Codec>(&mut self, v: &T) {
        v.put(&mut self.buf);
        if self.buf.len() >= 1 << 20 {
            self.flush();
        }
    }
    fn all<T: Codec>(&mut self, vs: &[T]) {
        vs.len().put(&mut self.buf);
        for v in vs {
            self.put(v);
        }
    }
    fn bytes(&mut self, b: &[u8]) {
        self.flush();
        b.len().hash(&mut self.h);
        self.h.write(b);
    }
    fn flush(&mut self) {
        self.h.write(&self.buf);
        self.buf.clear();
    }
    fn finish(mut self) -> u64 {
        self.flush();
        self.h.finish()
    }
}

/// The cache key of `from_plan(o, city, plan, terrain, buildings)`: 16 hex digits.
pub fn key(o: &StreetOptions, city: &StreetCity, plan: &Plan, terrain: &Terrain, buildings: &BuildingIndex) -> String {
    let mut f = Feed::new();
    f.put(&FORMAT);
    f.put(&STREET_WORLD_SOURCE_HASH);
    // the options as they print, but for the two highway sets, sorted (a set's order changes run to run)
    let mut oc = o.clone();
    let sets = [std::mem::take(&mut oc.exclude_highways), std::mem::take(&mut oc.unmarked_highways)];
    f.put(&format!("{oc:?}"));
    f.put(&sets);
    f.all(&city.segments);
    f.put(&city.intersections);
    f.put(&city.crossings);
    f.put(&city.crossing_nodes);
    f.put(&city.continental);
    f.all(&plan.entries);
    f.all(&plan.nodes);
    let g = &terrain.grid;
    f.put(&(g.meta.version.clone(), g.meta.origin_x, g.meta.origin_z, g.meta.cell_size));
    f.put(&(g.meta.width, g.meta.height, g.meta.nodata));
    f.put(&g.lidar);
    f.put(&g.topobathy);
    f.put(&(g.height_scale, terrain.carpet_lift));
    f.all(&buildings.rings);
    for (name, on) in switches() {
        f.put(&(name, on));
    }
    // (`--street-relief`) the measured relief the build reads, by its data's id
    if let Some((_, id)) = crate::ground::measured_relief() {
        f.put(&("MEASURED_RELIEF", id));
    }
    f.put(&eo_data::groundscale::scale());
    match eo_data::DataPaths::discover() {
        Ok(p) => {
            let standards = p.repo_root.join("scripts/world-data/sources");
            let mut tables: Vec<PathBuf> = std::fs::read_dir(&standards).map(|d| d.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect()).unwrap_or_default();
            tables.sort();
            let files = tables.into_iter().chain(RUNTIME_SF_FILES.iter().map(|n| p.sf(n)));
            for path in files {
                f.put(&path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
                match std::fs::read(&path) {
                    Ok(b) => f.bytes(&b),
                    Err(_) => f.put(&"missing"),
                }
            }
        }
        Err(_) => f.put(&"no data paths"),
    }
    format!("{:016x}", f.finish())
}

// ---------------------------------------------------------------------------
// the entry
// ---------------------------------------------------------------------------

/// `<cache>/street-world/<key>.bin`.
pub fn entry_path(cache: &Path, key: &str) -> PathBuf {
    cache.join(STAGE).join(format!("{key}.bin"))
}

/// Write `w` as the entry for `key` (a temporary file renamed over the
/// entry, so a reader never sees half of one). The entry's size in bytes.
pub fn store(cache: &Path, key: &str, w: &StreetWorld) -> std::io::Result<u64> {
    let path = entry_path(cache, key);
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    FORMAT.put(&mut b);
    key.to_string().put(&mut b);
    b.extend_from_slice(&encode(w));
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("tmp{}-{:?}", std::process::id(), std::thread::current().id()).replace(['(', ')'], ""));
    std::fs::write(&tmp, &b).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    std::fs::rename(&tmp, &path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    Ok(b.len() as u64)
}

/// Why an entry was not read.
#[derive(Clone, Debug, PartialEq)]
pub enum Miss {
    /// `--no-street-world-cache`: built fresh, the entry written.
    Forced,
    /// No entry for this key.
    Absent,
    /// An entry that is not this format and key, or does not read whole.
    Unreadable,
}

/// The entry for `key` on `inputs` (taken on a hit, left on a miss).
pub fn load(cache: &Path, key: &str, inputs: &mut Option<Inputs>) -> Result<StreetWorld, Miss> {
    let Ok(bytes) = std::fs::read(entry_path(cache, key)) else {
        return Err(Miss::Absent);
    };
    let r = &mut Reader::new(&bytes);
    let header = (|| (r.bytes::<8>()? == *MAGIC && String::get(r)? == FORMAT && String::get(r)? == key).then_some(()))();
    if header.is_none() {
        return Err(Miss::Unreadable);
    }
    decode(&bytes[r.pos..], inputs).ok_or(Miss::Unreadable)
}

/// What `from_plan_cached` did.
#[derive(Clone, Debug)]
pub enum Outcome {
    /// Read from the cache: the key and the read, in ms.
    Hit { key_ms: f64, read_ms: f64, bytes: u64 },
    /// Built (`from_plan`); the entry written (its size) or why not.
    Built { miss: Miss, key_ms: f64, build_ms: f64, write_ms: f64, wrote: Result<u64, String> },
    /// No cache folder: built as without the cache.
    Uncached,
}

impl StreetWorld {
    /// `from_plan`, read from the cache folder `cache` when it holds the
    /// world for these inputs (`key`), else built and written there.
    /// `rebuild` (`--no-street-world-cache`) builds even when the entry is
    /// there, and writes it again. No folder: `from_plan`, nothing read or written.
    pub fn from_plan_cached(o: StreetOptions, city: StreetCity, plan: Plan, terrain: Terrain, buildings: BuildingIndex, cache: Option<&Path>, rebuild: bool) -> (Self, Outcome) {
        let Some(cache) = cache else {
            return (Self::from_plan(o, city, plan, terrain, buildings), Outcome::Uncached);
        };
        let t = std::time::Instant::now();
        let key = key(&o, &city, &plan, &terrain, &buildings);
        let key_ms = t.elapsed().as_secs_f64() * 1e3;
        let mut inputs = Some((o, city, terrain, buildings));
        let miss = if rebuild {
            Miss::Forced
        } else {
            let t = std::time::Instant::now();
            match load(cache, &key, &mut inputs) {
                Ok(w) => {
                    let bytes = std::fs::metadata(entry_path(cache, &key)).map(|m| m.len()).unwrap_or(0);
                    return (w, Outcome::Hit { key_ms, read_ms: t.elapsed().as_secs_f64() * 1e3, bytes });
                }
                Err(miss) => miss,
            }
        };
        let (o, city, terrain, buildings) = inputs.expect("a miss leaves the inputs");
        let t = std::time::Instant::now();
        let w = Self::from_plan(o, city, plan, terrain, buildings);
        let build_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = std::time::Instant::now();
        let wrote = store(cache, &key, &w).map_err(|e| e.to_string());
        let write_ms = t.elapsed().as_secs_f64() * 1e3;
        (w, Outcome::Built { miss, key_ms, build_ms, write_ms, wrote })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Switches the key reads through the options (`StreetOptions::load` copies them).
    const SWITCHES_IN_OPTIONS: &[&str] =
        &["PAVEMENT_REPAIRS", "GUTTER_PAN", "AUTO_MERGE_GAPS", "PROCEDURAL_SIGNS", "STREETSCAPE_TRAFFIC_LAWS"];

    /// Switches that change how the world is built, not the world: each is
    /// left out of the key, so turning it reuses the cached world, and each
    /// names the test that proves its world bit for bit the same.
    const SWITCHES_SAME_WORLD: &[&str] = &[
        "GROUPED_FIT", // `--no-driveway-groups`: driveway::tests::grouped_driveway_fit_matches_one_at_a_time_bit_for_bit
    ];

    fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                rust_files(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }

    /// A switch added to the crate and not to the key would leave a stale
    /// world in the cache when it is turned: every `static NAME: Atomic..`
    /// the sources declare is one `switches` reads.
    #[test]
    fn every_switch_is_in_the_key() {
        let mut files = vec![];
        rust_files(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
        let mut keyed = HashSet::new();
        for (name, _) in switches() {
            assert!(keyed.insert(name.to_string()), "duplicate street world cache switch {name}");
        }
        keyed.extend(SWITCHES_IN_OPTIONS.iter().chain(SWITCHES_SAME_WORLD).map(|s| s.to_string()));
        let mut missing = vec![];
        let mut seen = 0;
        for f in &files {
            let stem = f.file_stem().unwrap().to_string_lossy().into_owned();
            for line in std::fs::read_to_string(f).unwrap().lines() {
                let Some((name, ty)) = line.trim_start().strip_prefix("static ").and_then(|r| r.split_once(':')) else { continue };
                if !ty.contains("Atomic") {
                    continue;
                }
                seen += 1;
                let name = if name.trim() == "ON" { format!("ON({stem})") } else { name.trim().to_string() };
                if !keyed.contains(&name) {
                    missing.push(format!("{}: {name}", f.display()));
                }
            }
        }
        assert!(seen >= 25, "only {seen} switches found: the scan no longer reads the sources");
        assert!(missing.is_empty(), "switches the street world cache key does not read (add them to `switches`): {missing:?}");
    }

    fn tiny_city(width: f64) -> StreetCity {
        let json = format!(
            r#"{{"segments":[{{"id":"a","k":"a:0","sid":"sf-street-1","hw":"residential","w":{width},"ln":2,"sw":2.5,"p":[0,0,120,0]}},{{"id":"b","k":"b:0","sid":"sf-street-2","hw":"residential","w":10,"ln":2,"sw":2.5,"p":[60,-60,60,60]}}],"intersections":[{{"id":"n","x":60,"z":0}}]}}"#
        );
        StreetCity::from_json(json.as_bytes()).unwrap()
    }

    fn tiny_terrain(h: f32) -> Terrain {
        let meta = eo_data::ElevationMeta { version: "test".into(), origin_x: -200.0, origin_z: -200.0, cell_size: 8.0, width: 50, height: 50, nodata: -32768 };
        let grid = eo_data::ElevationGrid { meta, lidar: vec![h; 2500], topobathy: vec![-32768; 2500], height_scale: 1.0 };
        Terrain { grid: Arc::new(grid), carpet_lift: 0.02 }
    }

    /// The key is the same for the same inputs loaded again, and changes
    /// with each input the build reads.
    #[test]
    fn the_key_follows_every_input() {
        let o = StreetOptions::load().unwrap();
        let ring = |x: f64| BuildingIndex::new(vec![vec![[x, 10.0], [x + 5.0, 10.0], [x + 5.0, 15.0]]]);
        let key_of = |o: &StreetOptions, width: f64, h: f32, x: f64| {
            let city = tiny_city(width);
            let plan = crate::plan::build_plan(&city, o);
            key(o, &city, &plan, &tiny_terrain(h), &ring(x))
        };
        let k = key_of(&o, 10.0, 5.0, 0.0);
        assert_eq!(k.len(), 16);
        // the options loaded again (their highway sets in another order): the same key
        assert_eq!(k, key_of(&StreetOptions::load().unwrap(), 10.0, 5.0, 0.0));
        let mut moved = o.clone();
        moved.road_lift += 1e-6;
        assert_ne!(k, key_of(&moved, 10.0, 5.0, 0.0), "an option");
        let mut moved = o.clone();
        moved.exclude_highways.insert("test".into());
        assert_ne!(k, key_of(&moved, 10.0, 5.0, 0.0), "a highway set");
        assert_ne!(k, key_of(&o, 10.5, 5.0, 0.0), "the street city");
        assert_ne!(k, key_of(&o, 10.0, 5.5, 0.0), "the terrain");
        assert_ne!(k, key_of(&o, 10.0, 5.0, 1.0), "a building");
        let city = tiny_city(10.0);
        let mut plan = crate::plan::build_plan(&city, &o);
        plan.entries[0].trim_start += 1e-9;
        assert_ne!(k, key(&o, &city, &plan, &tiny_terrain(5.0), &ring(0.0)), "the plan");
    }

    /// Build the whole city's street world (its optional parts on, so they
    /// are written too), write it, read it back on inputs loaded again: the
    /// same world to the bit, and the same near, far and drawn tiles.
    #[test]
    fn a_cached_world_reads_back_as_built() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        drop(city);
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let inputs = || {
            let mut o = StreetOptions::load().unwrap();
            (o.tapers, o.bikeways, o.midblock, o.market_brick, o.lot_surface, o.kerb_stalls) = (true, true, true, true, true, true);
            let city = StreetCity::load().unwrap();
            let plan = crate::plan::build_plan(&city, &o);
            let terrain = Terrain { grid: grid.clone(), carpet_lift: o.open_ground_lift };
            (o, city, plan, terrain, BuildingIndex::new(rings.clone()))
        };
        let dir = std::env::temp_dir().join(format!("eo-street-world-cache-city-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // (compared with the build it was written from: two builds differ in
        // the order of `paving_owners`' lists, see the module note)
        let (o, city, plan, terrain, buildings) = inputs();
        let (built, out) = StreetWorld::from_plan_cached(o, city, plan, terrain, buildings, Some(&dir), false);
        eprintln!("first: {out:?}");
        assert!(matches!(out, Outcome::Built { miss: Miss::Absent, wrote: Ok(_), .. }), "{out:?}");
        assert!(built.lots.is_some() && built.bike_dims.is_some() && built.stall_dims.is_some() && built.brick_walks.iter().any(|&b| b), "the optional parts were built");

        let (o, city, plan, terrain, buildings) = inputs();
        let (read, out) = StreetWorld::from_plan_cached(o, city, plan, terrain, buildings, Some(&dir), false);
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("second: {out:?}");
        assert!(matches!(out, Outcome::Hit { .. }), "{out:?}");
        assert!(encode(&built) == encode(&read), "the world read back differs from the one built");
        let keys = built.tile_keys();
        for t in keys.iter().step_by((keys.len() / 24).max(1)) {
            assert_eq!(format!("{:?}", built.tile_mesh(*t)), format!("{:?}", read.tile_mesh(*t)), "near tile {t:?}");
            assert_eq!(format!("{:?}", built.far_tile_mesh(*t)), format!("{:?}", read.far_tile_mesh(*t)), "far tile {t:?}");
            assert_eq!(format!("{:?}", built.drawn_mesh(*t)), format!("{:?}", read.drawn_mesh(*t)), "drawn tile {t:?}");
        }
    }

    fn tiny_inputs() -> (StreetOptions, StreetCity, Plan, Terrain, BuildingIndex) {
        let o = StreetOptions::load().unwrap();
        let city = tiny_city(10.0);
        let plan = crate::plan::build_plan(&city, &o);
        (o, city, plan, tiny_terrain(5.0), BuildingIndex::new(vec![vec![[20.0, 10.0], [25.0, 10.0], [25.0, 15.0]]]))
    }

    /// A missing, truncated, overlong, other-format or other-key entry is
    /// not read (the inputs are left for the build) and is built and written
    /// again; the rebuild switch builds over a good entry; no folder, no cache.
    #[test]
    fn a_bad_entry_is_built_again() {
        let dir = std::env::temp_dir().join(format!("eo-street-world-cache-bad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let run = |rebuild: bool| {
            let (o, city, plan, terrain, buildings) = tiny_inputs();
            StreetWorld::from_plan_cached(o, city, plan, terrain, buildings, Some(&dir), rebuild).1
        };
        let built = |out: Outcome, why: Miss| matches!(out, Outcome::Built { miss, wrote: Ok(_), .. } if miss == why);
        assert!(built(run(false), Miss::Absent));
        assert!(matches!(run(false), Outcome::Hit { .. }));

        let (o, city, plan, terrain, buildings) = tiny_inputs();
        let k = key(&o, &city, &plan, &terrain, &buildings);
        let mut ins = Some((o, city, terrain, buildings));
        let path = entry_path(&dir, &k);
        let good = std::fs::read(&path).unwrap();
        let mut other_format = good.clone();
        other_format[7] ^= 1;
        for bad in [good[..good.len() - 1].to_vec(), [good.as_slice(), &[0]].concat(), other_format, good[..good.len() / 2].to_vec()] {
            std::fs::write(&path, &bad).unwrap();
            assert_eq!(load(&dir, &k, &mut ins).err(), Some(Miss::Unreadable));
            assert!(ins.is_some(), "the inputs are left for the build");
            assert!(built(run(false), Miss::Unreadable));
            assert!(matches!(run(false), Outcome::Hit { .. }), "written again");
        }
        std::fs::write(entry_path(&dir, "0000000000000000"), &good).unwrap();
        assert_eq!(load(&dir, "0000000000000000", &mut ins).err(), Some(Miss::Unreadable), "another key's entry");
        std::fs::remove_file(&path).unwrap();
        assert!(built(run(false), Miss::Absent));
        assert!(built(run(true), Miss::Forced), "--no-street-world-cache");
        assert!(matches!(run(false), Outcome::Hit { .. }));
        let (o, city, plan, terrain, buildings) = tiny_inputs();
        assert!(matches!(StreetWorld::from_plan_cached(o, city, plan, terrain, buildings, None, false).1, Outcome::Uncached));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
