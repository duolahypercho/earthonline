//! street wear as world-space decals, placed per 128 m street tile by
//! deterministic rules on the street plan (eo-street), streamed with the
//! tile's near pack through the budgeted upload queue (its records and cells
//! through the upload stager), and applied in the street material's own
//! fragment shading (cc0.wgsl `cc0_street_decals`), so a decal is lit,
//! shadowed, wetted and fogged exactly as the surface it lies on and needs no
//! pass of its own. Every decal draws an ambientCG or Poly Haven scan (or
//! uses one as its mask): see `cc0.wgsl`.
//!
//! Rules (all keyed on the run id and station, so every tile that sees a run
//! places the same decals):
//!
//! * wheel paths: two strips per travel lane at the lane centre +- half a
//!   passenger car's track, merged along straight stretches; lanes are the
//!   gaps between the run's own lane paint (centre, dividers, edge and
//!   parking lines) inside the moving carriageway;
//! * the oil drip line down each lane's centre, and oil drips in the parking
//!   lanes, one chance per stall (`caMetric('parking-stall-desirable-size')`
//!   length), both masked by a stain scan;
//! * tyre tracks: rubber laid down braking in the wheel paths before a run's
//!   intersection approaches (the lanes that travel toward it: right-hand
//!   traffic), and short pull-in tracks in the parking lanes;
//! * sewer manholes on a lane centre, at most one per `MANHOLE_STRETCH_M` of
//!   run (hash); utility vault covers beside the kerb (hash);
//! * storm-drain inlet grates in the gutter at the surveyed inlets (DataSF
//!   `sf-storm-drains.json.gz`, the SFPUC's catch basins and curb inlets: a
//!   survey beats a rule), snapped to the nearest kerbed run's gutter;
//! * utility-cut patches (longitudinal and transverse trenches) and cracked
//!   areas, denser within 1.5 m of the kerb and on busier classes;
//! * on the footway: chewing gum where people wait and walk most (near the
//!   surveyed transit stops and near shopfronts, more on busier classes),
//!   spill stains and cracked slabs.
//!
//! Grime along the gutter, up the kerb face and at the foot of walls is not a
//! decal: it follows the kerb line and the wall base everywhere (cc0.wgsl
//! `cc0_gutter_grime`, `cc0_kerb_grime`, `cc0_wall_base`).
//!
//! A tile's decals cover only its own 32 x 32 grid of 4 m cells, but are
//! gathered from the runs of the tile and its eight neighbours, so a decal
//! crossing a tile edge is drawn on both sides.

use eo_street::StreetWorld;
use std::sync::OnceLock;

/// Decal kinds (cc0.wgsl `CC0_DK_*`).
pub const DK_WHEEL: u32 = 0;
pub const DK_OIL_LINE: u32 = 1;
pub const DK_OIL_SPOT: u32 = 2;
pub const DK_PATCH: u32 = 3;
pub const DK_CRACK: u32 = 4;
pub const DK_MANHOLE: u32 = 5;
pub const DK_VAULT: u32 = 6;
pub const DK_GUM: u32 = 7;
pub const DK_STAIN: u32 = 8;
pub const DK_WALK_CRACK: u32 = 9;
pub const DK_TYRE: u32 = 10;
pub const DK_GRATE: u32 = 11;
/// Weathering only (`--grime`, `set_weathering`): the corner daylighting's red
/// kerb paint (CVC 22500(n), `no-parking-crosswalk-daylighting` on the vehicle
/// approach side), faded and chipped (weathering.wgsl `wx_kerb_paint`).
pub const DK_KERB_PAINT: u32 = 12;
/// Weathering only: dirt along the building line at the walk's back edge.
pub const DK_WALK_EDGE: u32 = 13;

/// `--pavement-age` only: the street's pavement, one per straight stretch of a
/// run across its asphalt (kerb to kerb), its parameters the pavement's age
/// and condition from the city's survey (`RW_*` bits; cc0.wgsl `rw_surface`).
/// Kinds 14 and 15 are the street life's (street_life.rs).
pub const DK_SURFACE: u32 = 16;
/// `--road-wear` only: one travel lane's traffic wear, one per lane per
/// straight stretch, the lane's full width (in place of `DK_WHEEL` and
/// `DK_OIL_LINE`): soft overlapping tyre tracks and the drips between them
/// (cc0.wgsl `rw_lane`), its parameters the pavement's age and condition, its
/// stop ends and a transit stop beside it (`RW_*` bits).
pub const DK_LANE: u32 = 17;
/// (`--garage-floor-decals`) A garage drive aisle's directional tyre tracks
/// (two-way by default; bit 8 set when one-way). Ignored by outdoor streets;
/// sampled only on garage concrete decks (`cc0.wgsl` `cc0_garage_floor_decals`).
pub const DK_GARAGE_AISLE: u32 = 18;
/// Bit 8 of a `DK_GARAGE_AISLE` record's kind: one-way drive aisle (single centred lane).
pub const GARAGE_AISLE_ONE_WAY: u32 = 1 << 8;
/// (`--garage-floor-decals`) A contiguous row of garage stalls for centered oil drips and
/// pull-in tyre tracks: stall pitch in 2 mm units packed in bits 8..19, bit 20 set when
/// stalls extend toward `-px` (`GARAGE_ROW_INWARD_NEG`). Sampled only on garage decks.
pub const DK_GARAGE_STALL_ROW: u32 = 19;
pub const GARAGE_ROW_PITCH_SHIFT: u32 = 8;
pub const GARAGE_ROW_INWARD_NEG: u32 = 1 << 20;

/// Pack a `DK_GARAGE_AISLE` kind word (fits cleanly under 2^23 for exact f32 round-trip).
pub fn garage_aisle_kind(one_way: bool) -> u32 {
    DK_GARAGE_AISLE | if one_way { GARAGE_AISLE_ONE_WAY } else { 0 }
}

/// Pack a `DK_GARAGE_STALL_ROW` kind word (stall pitch in 2 mm units, fits cleanly under 2^23).
pub fn garage_stall_row_kind(pitch_m: f64, inward_neg: bool) -> u32 {
    let p = ((pitch_m * 500.0).round() as u32).clamp(1, 0xfff);
    DK_GARAGE_STALL_ROW | (p << GARAGE_ROW_PITCH_SHIFT) | if inward_neg { GARAGE_ROW_INWARD_NEG } else { 0 }
}

/// (`--world-decals`, `--no-world-decals`) Generalized Y-banded world PBR weathering decals
/// for stations, bridges, plazas, and landmarks (`cc0.wgsl` `cc0_world_decals`).
///
/// Bit layout of `Decal::kind` (strictly `< 2^23` for exact `f32` round-trip in the GPU buffer):
/// * bits `0..=7`: base kind (`DK_STATION_SCUFF..=DK_PLAZA_PATINA`)
/// * bits `8..=19`: 12-bit quantized world Y center (`-40.0 m .. +471.875 m` in `0.125 m` steps)
/// * bits `20..=21`: 2-bit vertical half-band tolerance (`WORLD_DECAL_BAND_*`)
/// * bit `22`: variant bit (`WORLD_DECAL_VARIANT_ALT`)
///
/// Station commuter lane marble scuffs & bench halos (`alt=false`), or dense faregate/escalator
/// rubber tracking & baseboard mop grime (`alt=true`).
pub const DK_STATION_SCUFF: u32 = 20;
/// Station stair-nosing wear (upward) & vertical concrete vault water-seepage streaks (`alt=false`),
/// or trackbed oil/grease (`alt=true`).
pub const DK_STATION_VAULT_STREAK: u32 = 21;
/// Bridge 6-lane GGB / 5-lane Bay Bridge vehicular tire polish & center oil (`alt=false`),
/// or pedestrian walkway center foot-wear & railing-base salt grime (`alt=true`).
pub const DK_BRIDGE_DECK_WEAR: u32 = 22;
/// Bridge expansion-joint tar/grime bands (`alt=false`), or toll-lane braking skid & oil spots (`alt=true`).
pub const DK_BRIDGE_JOINT_GRIME: u32 = 23;
/// Bridge vertical salt-air rust streaks under tower rivets/ledges/drains (`alt=false`),
/// or paint-chalk & lower-deck exhaust soot (`alt=true`).
pub const DK_BRIDGE_RUST_STREAK: u32 = 24;
/// Plaza & park patina: Ferry Building arcade wear / Dolores walkway & court scuffs (`alt=false`),
/// or Conservatory damp brick moss/water rings (upward) & cornice rainwater drips (vertical) (`alt=true`).
pub const DK_PLAZA_PATINA: u32 = 25;
/// How far past a lid's or grate's own iron its record is listed for the
/// shader's covers to see: their clearance (2.5 m, cc0.wgsl `CV_CLEAR_M`) plus a
/// cover's own reach.
pub const COVER_CLEAR_M: f32 = 3.2;
/// (`--kerb-marks`) A painted kerb zone: `seed` is its colour (`KERB_*`) plus a
/// hash below one.
pub const DK_KERB_ZONE: u32 = 26;
/// (`--kerb-marks`) A house number stencilled on the kerb top beside a driveway.
pub const DK_KERB_NUMBER: u32 = 27;
/// (`--kerb-marks`) A sewer vent lid in the walk near the kerb, one per house.
pub const DK_VENT: u32 = 28;

/// The colours of California Vehicle Code 21458 (standards table `curb-colors`),
/// as San Francisco paints them: red no stopping, white passenger loading
/// (theatres, hotels, schools), green short-stay parking (shops), yellow
/// loading (shop streets), blue accessible parking.
pub const KERB_RED: u32 = 0;
pub const KERB_WHITE: u32 = 1;
pub const KERB_GREEN: u32 = 2;
pub const KERB_YELLOW: u32 = 3;
pub const KERB_BLUE: u32 = 4;

/// The colour a building's record asks at its kerb, or None.
pub fn kerb_colour_for(amenity: &str, building: &str) -> Option<u32> {
    Some(match (amenity, building) {
        ("theatre" | "cinema" | "school" | "place_of_worship" | "motel" | "hotel", _) | (_, "hotel" | "school") => KERB_WHITE,
        ("bank" | "pharmacy" | "cafe" | "convenience" | "bakery" | "dry_cleaning" | "post_office" | "fast_food", _) => KERB_GREEN,
        ("supermarket" | "restaurant" | "bar" | "pub" | "marketplace", _) | (_, "retail" | "commercial" | "supermarket") => KERB_YELLOW,
        ("hospital" | "clinic" | "library" | "social_facility" | "community_centre", _) => KERB_BLUE,
        _ => return None,
    })
}

static KERB_PLACES: OnceLock<Vec<([f64; 2], u32)>> = OnceLock::new();

/// eo-app, once, before any street tile cooks: the buildings that ask a kerb
/// colour (their centre, `KERB_*`), in world metres.
pub fn set_kerb_places(places: Vec<([f64; 2], u32)>) {
    let _ = KERB_PLACES.set(places);
}

/// (`--kerb-marks`) The painted zones, stencilled numbers and vents of one run
/// between stations `first` and `last`.
fn kerb_marks(out: &mut Vec<Decal>, world: &StreetWorld, ei: usize, first: usize, last: usize) {
    let e = &world.plan.entries[ei];
    let g = &world.geoms[ei];
    let st = &g.stations;
    if e.highway == "service" || st.len() < 2 || first >= st.len() - 1 {
        return;
    }
    let std_ = standards();
    let (s_lo, s_hi) = (st[first].s, st[last.min(st.len() - 1)].s);
    let run = eo_street::hash32(&e.id);
    let half = e.half;
    let kerbed = |wi: usize| e.walks[wi] >= world.o.min_sidewalk_width;
    let mut zone = |out: &mut Vec<Decal>, wi: usize, a: f64, b: f64, colour: u32, salt: u32| {
        let side = if wi == 0 { 1.0 } else { -1.0 };
        let (a, b) = (a.max(s_lo), b.min(s_hi));
        if b - a < 0.3 || !kerbed(wi) {
            return;
        }
        // in pieces, so a bend keeps the paint on the kerb
        let n = ((b - a) / 4.0).ceil().max(1.0) as usize;
        for i in 0..n {
            let (p, q) = (a + (b - a) * i as f64 / n as f64, a + (b - a) * (i + 1) as f64 / n as f64);
            if let (Some(p), Some(q)) = (at_s(g, p, side * (half + 0.05)), at_s(g, q, side * (half + 0.05))) {
                push_strip(out, p, q, KERB_PAINT_HALF_M as f32, DK_KERB_ZONE, colour as f32 + 0.999 * hash(run ^ salt, (wi as u32) << 8 | colour));
            }
        }
    };
    // the points near this stretch, each on the kerb it stands beside
    let mid = &st[(first + last.min(st.len() - 1)) / 2];
    let reach = (s_hi - s_lo) * 0.5 + 45.0;
    let beside = |p: [f64; 2], out_to: f64| -> Option<(usize, f64)> {
        if (p[0] - mid.x).hypot(p[1] - mid.z) > reach {
            return None;
        }
        let i = (first..=last.min(st.len() - 1)).min_by(|&a, &b| {
            (p[0] - st[a].x).hypot(p[1] - st[a].z).total_cmp(&(p[0] - st[b].x).hypot(p[1] - st[b].z))
        })?;
        let f = &st[i];
        let along = (p[0] - f.x) * f.tx + (p[1] - f.z) * f.tz;
        let across = (p[0] - f.x) * f.nx + (p[1] - f.z) * f.nz;
        let s = f.s + along;
        let off = across.abs() - half;
        (s >= s_lo && s < s_hi && off > -0.5 && off < out_to).then_some((usize::from(across < 0.0), s))
    };
    let hot = Hotspots::get();
    let stall = std_.stall_length_m.max(5.0);
    let near = |g: &std::collections::HashMap<(i32, i32), Vec<[f64; 2]>>, cell: f64| -> Vec<[f64; 2]> {
        let r = (reach / cell).ceil() as i32;
        let (cx, cz) = ((mid.x / cell).floor() as i32, (mid.z / cell).floor() as i32);
        (-r..=r).flat_map(|dz| (-r..=r).map(move |dx| (cx + dx, cz + dz))).filter_map(|k| g.get(&k)).flatten().copied().collect()
    };
    for p in near(&hot.hydrants, hot.cell) {
        if let Some((wi, s)) = beside(p, 4.0) {
            zone(out, wi, s - std_.hydrant_m, s + std_.hydrant_m, KERB_RED, 0x41);
        }
    }
    for p in near(&hot.stops, hot.cell) {
        if let Some((wi, s)) = beside(p, 5.0) {
            zone(out, wi, s - stall * 1.5, s + stall * 1.5, KERB_RED, 0x42);
        }
    }
    if let Some(places) = KERB_PLACES.get() {
        for &(p, colour) in places {
            if let Some((wi, s)) = beside(p, e.walks[0].max(e.walks[1]) + 18.0) {
                let len = if colour == KERB_WHITE { stall * 2.0 } else { stall };
                zone(out, wi, s - len * 0.5, s + len * 0.5, colour, 0x43 + colour);
            }
        }
    }
    // red at each driveway's edges, a number beside some of them
    for wi in 0..2 {
        let side = if wi == 0 { 1.0 } else { -1.0 };
        for (n, (flare_lo, flare_hi)) in e.driveway_spans(wi).into_iter().enumerate() {
            zone(out, wi, flare_lo - 0.6, flare_lo, KERB_RED, 0x51 + n as u32);
            zone(out, wi, flare_hi, flare_hi + 0.6, KERB_RED, 0x71 + n as u32);
            let s = flare_hi + 1.0;
            let h = hash(run ^ 0x9a17, (n as u32) << 1 | wi as u32);
            if h < 0.4 && s >= s_lo && s + 0.45 < s_hi && kerbed(wi) {
                if let (Some(p), Some(q)) = (at_s(g, s, side * (half + 0.08)), at_s(g, s + 0.44, side * (half + 0.08))) {
                    push_strip(out, p, q, 0.075, DK_KERB_NUMBER, hash(run ^ 0x33c1, (n as u32) << 1 | wi as u32));
                }
            }
        }
        // a vent lid at each house's walk (a 25 ft lot; residential runs)
        if e.highway == "residential" && kerbed(wi) {
            let mut k = (s_lo / 7.62).ceil() as i64;
            while (k as f64) * 7.62 < s_hi {
                let h = hash(run ^ 0x5ee7, (k as u32) << 1 | wi as u32);
                let s = k as f64 * 7.62 + 2.0 * h as f64;
                if h < 0.75 && s + 0.16 < s_hi {
                    let u = side * (half + 0.35 + 0.3 * hash(run ^ 0x11, k as u32) as f64);
                    if let (Some(p), Some(q)) = (at_s(g, s, u), at_s(g, s + 0.2, u)) {
                        push_strip(out, p, q, 0.1, DK_VENT, hash(run ^ 0x71d, (k as u32) << 1 | wi as u32));
                    }
                }
                k += 1;
            }
        }
    }
}

pub const WORLD_DECAL_Y_SHIFT: u32 = 8;
pub const WORLD_DECAL_Y_MASK: u32 = 0xfff;
pub const WORLD_DECAL_Y_OFFSET_M: f32 = -40.0;
pub const WORLD_DECAL_Y_STEP_M: f32 = 0.125;

pub const WORLD_DECAL_BAND_SHIFT: u32 = 20;
/// `+-1.60 m` vertical half-band (floors, decks, walkways, plazas — isolates multi-level stations & double-deck bridges).
pub const WORLD_DECAL_BAND_FLOOR: u32 = 0;
/// `+-0.75 m` vertical half-band (stair nosings, curbs, tight thresholds).
pub const WORLD_DECAL_BAND_TIGHT: u32 = 1;
/// `+-3.50 m` vertical half-band (vertical vault seepage, baseboard grime, cornice drips).
pub const WORLD_DECAL_BAND_WALL: u32 = 2;
/// `+-8.00 m` vertical half-band (tall bridge tower rust/chalk streaks).
pub const WORLD_DECAL_BAND_TALL: u32 = 3;

/// Bit 22 of a world decal kind word (secondary style variant; stays `< 2^23`).
pub const WORLD_DECAL_VARIANT_ALT: u32 = 1 << 22;

/// True when `kind`'s low byte is one of `DK_STATION_SCUFF..=DK_PLAZA_PATINA`.
pub fn is_world_decal_kind(kind: u32) -> bool {
    let k8 = kind & 255;
    (DK_STATION_SCUFF..=DK_PLAZA_PATINA).contains(&k8)
}

/// Vertical half-height tolerance (m) for a 2-bit `WORLD_DECAL_BAND_*` code.
pub fn world_decal_band_half_m(band: u32) -> f32 {
    match band & 3 {
        WORLD_DECAL_BAND_TIGHT => 0.75,
        WORLD_DECAL_BAND_WALL => 3.50,
        WORLD_DECAL_BAND_TALL => 8.00,
        _ => 1.60,
    }
}

/// Pack a world decal kind word (base kind, quantized Y center, vertical half-band, alt variant).
/// Guaranteed `< 2^23` so `u32(kind as f32 + 0.5)` round-trips losslessly in WGSL.
pub fn pack_world_decal_kind(base_kind: u32, y_center_m: f32, band: u32, alt_variant: bool) -> u32 {
    let q = ((y_center_m - WORLD_DECAL_Y_OFFSET_M) / WORLD_DECAL_Y_STEP_M)
        .round()
        .clamp(0.0, WORLD_DECAL_Y_MASK as f32) as u32;
    (base_kind & 255)
        | (q << WORLD_DECAL_Y_SHIFT)
        | ((band & 3) << WORLD_DECAL_BAND_SHIFT)
        | if alt_variant { WORLD_DECAL_VARIANT_ALT } else { 0 }
}

/// Unpack `(base_kind, y_center_m, y_half_band_m, alt_variant)` from a packed world decal kind.
pub fn unpack_world_decal_kind(kind: u32) -> (u32, f32, f32, bool) {
    let base = kind & 255;
    let q = (kind >> WORLD_DECAL_Y_SHIFT) & WORLD_DECAL_Y_MASK;
    let y_center = WORLD_DECAL_Y_OFFSET_M + q as f32 * WORLD_DECAL_Y_STEP_M;
    let band = (kind >> WORLD_DECAL_BAND_SHIFT) & 3;
    let alt = (kind & WORLD_DECAL_VARIANT_ALT) != 0;
    (base, y_center, world_decal_band_half_m(band), alt)
}

/// Ergonomic builder for Y-banded world PBR weathering decals (`DK_STATION_SCUFF..=DK_PLAZA_PATINA`).
#[derive(Clone, Copy, Debug)]
pub struct WorldDecal {
    pub center: [f32; 3],
    pub axis_xz: [f32; 2],
    pub half_extent: [f32; 2],
    pub kind: u32,
    pub band: u32,
    pub alt_variant: bool,
    pub seed: f32,
    pub intensity: f32,
}

impl WorldDecal {
    pub fn new(center: [f32; 3], axis_xz: [f32; 2], half_extent: [f32; 2], kind: u32, seed: f32) -> Self {
        Self {
            center,
            axis_xz,
            half_extent,
            kind,
            band: WORLD_DECAL_BAND_FLOOR,
            alt_variant: false,
            seed,
            intensity: 1.0,
        }
    }

    pub fn with_band(mut self, band: u32) -> Self {
        self.band = band & 3;
        self
    }

    pub fn with_alt(mut self, alt: bool) -> Self {
        self.alt_variant = alt;
        self
    }

    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity.clamp(0.125, 1.5);
        self
    }

    pub fn to_decal(self) -> Decal {
        let len = (self.axis_xz[0] * self.axis_xz[0] + self.axis_xz[1] * self.axis_xz[1]).sqrt();
        let a = if len > 1e-6 { [self.axis_xz[0] / len, self.axis_xz[1] / len] } else { [1.0, 0.0] };
        let h = self.seed.rem_euclid(1.0).min(0.998);
        let seed = if (self.intensity - 1.0).abs() < 1e-4 {
            h
        } else {
            (self.intensity.clamp(0.125, 1.5) * 8.0).round().clamp(1.0, 12.0) + h
        };
        Decal {
            c: [self.center[0], self.center[2]],
            a,
            half: [self.half_extent[0].max(0.05), self.half_extent[1].max(0.05)],
            kind: pack_world_decal_kind(self.kind, self.center[1], self.band, self.alt_variant),
            seed,
        }
    }
}

/// The parameters a `DK_SURFACE` or `DK_LANE` record carries above its kind's
/// low byte. The record's kind is a float the shader rounds back with
/// `u32(kind + 0.5)`, exact only under 2^23 (past it an f32 cannot hold the
/// half), so every parameter stays in bits 8-22.
/// Pavement age in half years, 0..62 (`RW_AGE_UNKNOWN`: no resurfacing on record or no survey).
pub const RW_AGE_SHIFT: u32 = 8;
pub const RW_AGE_UNKNOWN: u32 = 63;
/// The Pavement Condition Index in steps of 2, 0..50 (`RW_PCI_UNKNOWN`: no survey here).
pub const RW_PCI_SHIFT: u32 = 14;
pub const RW_PCI_UNKNOWN: u32 = 63;
/// The decal's +along end is where its lane's traffic stops (a junction it approaches).
pub const RW_STOP_POS: u32 = 1 << 20;
/// The decal's -along end is where its lane's traffic stops.
pub const RW_STOP_NEG: u32 = 1 << 21;
/// A kerb lane beside a surveyed transit stop: buses pull in and stand here.
pub const RW_BUS: u32 = 1 << 22;

/// The pavement parameters of a record: (age in years or None, PCI or None).
pub fn rw_unpack(kind: u32) -> (Option<f32>, Option<u8>) {
    let a = (kind >> RW_AGE_SHIFT) & 63;
    let p = (kind >> RW_PCI_SHIFT) & 63;
    ((a != RW_AGE_UNKNOWN).then_some(a as f32 * 0.5), (p != RW_PCI_UNKNOWN).then_some((p * 2) as u8))
}

/// `kind` with the pavement's age (years) and condition packed above it.
pub fn rw_pack(kind: u32, age_years: Option<f32>, pci: Option<u8>) -> u32 {
    let a = age_years.map(|y| ((y * 2.0).round() as i64).clamp(0, 62) as u32).unwrap_or(RW_AGE_UNKNOWN);
    let p = pci.map(|v| (v.min(100) as u32 + 1) / 2).unwrap_or(RW_PCI_UNKNOWN);
    kind | a << RW_AGE_SHIFT | p << RW_PCI_SHIFT
}

/// Whether street tiles place the lanes' traffic wear (`DK_LANE`) in place of
/// the wheel strips and drip lines (`--road-wear`): off by default, so every
/// tile's records are as before.
static ROAD_WEAR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether street tiles place the pavement's age (`DK_SURFACE`, `--pavement-age`): off by default.
static PAVEMENT_AGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether garage decks receive aisle tyre-track and stall oil-drip decals
/// (`--garage-floor-decals`; on by default with `--garage-structures`, off with `--no-garage-floor-decals`).
static GARAGE_FLOOR_DECALS: crate::own_switch::Switch = crate::own_switch::Switch::new(true);

pub fn set_garage_floor_decals(on: bool) {
    GARAGE_FLOOR_DECALS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn garage_floor_decals() -> bool {
    GARAGE_FLOOR_DECALS.load(std::sync::atomic::Ordering::Relaxed)
}

static GARAGE_DECALS: OnceLock<std::sync::RwLock<std::collections::HashMap<(i32, i32), Vec<Decal>>>> = OnceLock::new();

/// Register per-garage aisle and stall-row decals (`garage_stalls::floor_decals`), indexed by
/// overlapping 128 m street tiles so `place` appends them before any tile cooks.
pub fn set_garage_decals(decals: Vec<Decal>) {
    let tile = eo_street::STREET_TILE_M as f32;
    let mut map: std::collections::HashMap<(i32, i32), Vec<Decal>> = std::collections::HashMap::new();
    for d in decals {
        let (mn, mx) = d.bounds();
        let tx0 = (mn[0] / tile).floor() as i32;
        let tx1 = (mx[0] / tile).floor() as i32;
        let tz0 = (mn[1] / tile).floor() as i32;
        let tz1 = (mx[1] / tile).floor() as i32;
        for tz in tz0..=tz1 {
            for tx in tx0..=tx1 {
                map.entry((tx, tz)).or_default().push(d);
            }
        }
    }
    let store = GARAGE_DECALS.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    *store.write().unwrap_or_else(|e| e.into_inner()) = map;
}

fn extend_garage_decals(key: (i32, i32), out: &mut Vec<Decal>) {
    if let Some(store) = GARAGE_DECALS.get() {
        if let Some(list) = store.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            out.extend_from_slice(list);
        }
    }
}

/// Whether generalized world PBR weathering decals (`DK_STATION_SCUFF..=DK_PLAZA_PATINA`) are
/// active (`--world-decals` default ON; `--no-world-decals` turns them off cleanly).
static WORLD_DECALS_ENABLED: crate::own_switch::Switch = crate::own_switch::Switch::new(true);
static WORLD_DECAL_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static WORLD_DECALS: OnceLock<std::sync::RwLock<std::collections::HashMap<(i32, i32), Vec<Decal>>>> = OnceLock::new();

pub fn set_world_decals_enabled(on: bool) {
    WORLD_DECALS_ENABLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn world_decals_enabled() -> bool {
    WORLD_DECALS_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

fn index_decals_into(map: &mut std::collections::HashMap<(i32, i32), Vec<Decal>>, decals: Vec<Decal>) {
    let tile = eo_street::STREET_TILE_M as f32;
    for d in decals {
        let (mn, mx) = d.bounds();
        let tx0 = (mn[0] / tile).floor() as i32;
        let tx1 = (mx[0] / tile).floor() as i32;
        let tz0 = (mn[1] / tile).floor() as i32;
        let tz1 = (mx[1] / tile).floor() as i32;
        for tz in tz0..=tz1 {
            for tx in tx0..=tx1 {
                map.entry((tx, tz)).or_default().push(d);
            }
        }
    }
}

/// Replace all registered world PBR weathering decals, indexed by overlapping 128 m street tiles.
pub fn set_world_decals(decals: Vec<Decal>) {
    let n = decals.len();
    let mut map: std::collections::HashMap<(i32, i32), Vec<Decal>> = std::collections::HashMap::new();
    index_decals_into(&mut map, decals);
    let store = WORLD_DECALS.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    *store.write().unwrap_or_else(|e| e.into_inner()) = map;
    WORLD_DECAL_COUNT.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// Append world PBR weathering decals (Embarcadero, GGB, Bay Bridge, Ferry, Conservatory, Dolores)
/// into the shared 128 m tile index without clearing decals registered by other subsystems.
pub fn add_world_decals(decals: Vec<Decal>) {
    if decals.is_empty() {
        return;
    }
    let n = decals.len();
    let store = WORLD_DECALS.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    let mut guard = store.write().unwrap_or_else(|e| e.into_inner());
    index_decals_into(&mut guard, decals);
    WORLD_DECAL_COUNT.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Total logical world decal records registered via `set_world_decals` / `add_world_decals`.
pub fn world_decal_count() -> usize {
    WORLD_DECAL_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// True when `world_decals_enabled()` is on and tile `key` contains at least one world decal.
pub fn has_world_decals_in_tile(key: (i32, i32)) -> bool {
    if !world_decals_enabled() || world_decal_count() == 0 {
        return false;
    }
    let Some(store) = WORLD_DECALS.get() else { return false };
    store.read().unwrap_or_else(|e| e.into_inner()).get(&key).is_some_and(|v| !v.is_empty())
}

/// Tile keys containing registered world decals (used to stream over-water bridge spans that lack street tiles).
pub fn world_decal_tiles() -> Vec<(i32, i32)> {
    if !world_decals_enabled() || world_decal_count() == 0 {
        return Vec::new();
    }
    let Some(store) = WORLD_DECALS.get() else { return Vec::new() };
    store
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(|(&k, v)| (!v.is_empty()).then_some(k))
        .collect()
}

/// Pack only the registered world decals for `key` (for tiles with no street spans, e.g. bridge main spans).
pub fn pack_world_only(key: (i32, i32)) -> Option<TileDecals> {
    if !world_decals_enabled() {
        return None;
    }
    let store = WORLD_DECALS.get()?;
    let list = store.read().unwrap_or_else(|e| e.into_inner()).get(&key)?.clone();
    if list.is_empty() {
        return None;
    }
    Some(pack(key, eo_street::STREET_TILE_M as f32, list))
}

fn extend_world_decals(key: (i32, i32), out: &mut Vec<Decal>) {
    if let Some(store) = WORLD_DECALS.get() {
        if let Some(list) = store.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            out.extend_from_slice(list);
        }
    }
}

/// Turn the lanes' traffic wear on or off (eo-app, with `--road-wear`, before the street streams).
pub fn set_road_wear(on: bool) {
    ROAD_WEAR.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn road_wear() -> bool {
    ROAD_WEAR.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn the pavement's age on or off (eo-app, with `--pavement-age`, before the street streams).
pub fn set_pavement_age(on: bool) {
    PAVEMENT_AGE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn pavement_age() -> bool {
    PAVEMENT_AGE.load(std::sync::atomic::Ordering::Relaxed)
}

/// The city's pavement survey (eo-data `pavement`, DataSF PCI), loaded on first
/// use; None without the file (every stretch then reads as unknown).
fn pavement() -> Option<&'static eo_data::pavement::Pavement> {
    static P: OnceLock<Option<eo_data::pavement::Pavement>> = OnceLock::new();
    P.get_or_init(|| {
        let paths = eo_data::DataPaths::discover().ok()?;
        match eo_data::pavement::Pavement::load(&paths) {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("road wear: no pavement survey ({e:#}); every street reads as of unknown age");
                None
            }
        }
    })
    .as_ref()
}

/// A stretch's pavement from the survey: the segment along it (within 12 m of
/// its middle in the surveyed plan, heading within 25 degrees). `mid` and
/// `dir` are world metres (the scaled ground plan).
pub fn pavement_at(mid: [f64; 2], dir: [f64; 2]) -> (Option<f32>, Option<u8>) {
    let Some(p) = pavement() else { return (None, None) };
    let s = eo_data::groundscale::scale();
    match p.segment_at([mid[0] / s, mid[1] / s], Some(dir), 12.0, 25.0) {
        Some((seg, _)) => (seg.age_years, Some(seg.pci)),
        None => (None, None),
    }
}

/// A run's interior joins between stretches: each lane or surface record
/// reaches this far past its stretch's end into the next (m), so the
/// neighbours overlap and the shader's strongest-wins leaves no gap.
const RW_OVERLAP_M: f64 = 0.75;

/// Whether street tiles place the weathering decals (`DK_KERB_PAINT`,
/// `DK_WALK_EDGE`): off by default, so every tile's records are as before.
static WEATHERING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turn the weathering decals on or off (eo-app, with `--grime`, before the street streams).
pub fn set_weathering(on: bool) {
    WEATHERING.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn weathering() -> bool {
    WEATHERING.load(std::sync::atomic::Ordering::Relaxed)
}

/// The kerb paint decal's half-width across the kerb line (m): it covers the
/// kerb face and top (the shader paints only those classes). INFERRED.
pub const KERB_PAINT_HALF_M: f64 = 0.3;
/// The building-line dirt strip's half-width (m), centred on the walk's back edge. INFERRED.
pub const WALK_EDGE_HALF_M: f64 = 0.55;

/// The street tile's grid: 32 x 32 cells of 4 m, at most 8 decals a cell.
pub const CELLS: usize = 32;
pub const CELL_SLOTS: usize = 8;
/// Decal records per tile slot.
pub const MAX_DECALS: usize = 1024;

/// Half a passenger car's track (1.5-1.7 m between tyre centres): the wheel
/// paths' offset from a lane centre. A vehicle dimension, not a street one.
pub const HALF_TRACK_M: f64 = 0.85;
/// A tyre's contact width (the tyre-track strips' width).
pub const TYRE_WIDTH_M: f64 = 0.2;
/// One manhole chance per stretch of run (55 %: about one cover every 80 m, as
/// sewer mains carry one at each junction and change of grade). Utility
/// spacing, not a street standard.
pub const MANHOLE_STRETCH_M: f64 = 45.0;

/// One decal: centre (x, z), unit axis along (x, z); half length, half
/// width, kind (as a float), seed.
#[derive(Clone, Copy, Debug)]
pub struct Decal {
    pub c: [f32; 2],
    pub a: [f32; 2],
    pub half: [f32; 2],
    pub kind: u32,
    pub seed: f32,
}

impl Decal {
    fn priority(&self) -> u32 {
        // street life (`--street-life`; its kinds carry parameters above the low byte):
        // after every other decal, so a full cell drops its pieces first.
        match self.kind & 255 {
            crate::street_life::DK_COLUMN => return 8,
            crate::street_life::DK_LIFE => return 9,
            // (`--pavement-age`) the pavement's age under every other decal: never dropped from a full cell
            DK_SURFACE => return 0,
            // (`--road-wear`) the lanes' wear: as the wheel strips it replaces
            DK_LANE => return 3,
            // (`--garage-floor-decals`) garage aisle tyre tracks and stall-row oil drips
            DK_GARAGE_AISLE => return 3,
            DK_GARAGE_STALL_ROW => return 4,
            // (`--world-decals`) station, bridge & landmark weathering: high priority so street gum/oil
            // overhead never starves subterranean station cells.
            DK_BRIDGE_JOINT_GRIME => return 1,
            DK_STATION_SCUFF
            | DK_STATION_VAULT_STREAK
            | DK_BRIDGE_DECK_WEAR
            | DK_BRIDGE_RUST_STREAK
            | DK_PLAZA_PATINA => return 2,
            _ => {}
        }
        match self.kind {
            DK_MANHOLE | DK_VAULT | DK_GRATE => 0,
            DK_PATCH | DK_KERB_PAINT | DK_KERB_ZONE | DK_KERB_NUMBER => 1,
            DK_VENT => 2,
            DK_CRACK | DK_WALK_CRACK => 2,
            DK_WHEEL => 3,
            DK_TYRE => 4,
            DK_OIL_SPOT | DK_STAIN => 5,
            DK_OIL_LINE => 6,
            _ => 7,
        }
    }
    // Include the inlet approach in the query grid, keeping the iron
    // footprint in the GPU record unchanged. See cc0_street_decals.
    fn query_half(&self) -> [f32; 2] {
        // (`--road-age`, `--pave-wear`) the shader's own covers stand clear of these (cc0.wgsl `cv_free`), so
        // every pixel such a cover could touch must find this record in its cell.
        if matches!(self.kind, DK_MANHOLE | DK_VAULT | DK_GRATE) && (crate::surface_wear::road_age() || crate::surface_wear::pave_wear()) {
            return [self.half[0] + COVER_CLEAR_M, self.half[1] + COVER_CLEAR_M];
        }
        if self.kind == DK_GRATE && crate::pbr_pipeline::wet_optics() {
            [self.half[0] * 3.0, self.half[1] * 1.5]
        } else {
            self.half
        }
    }

    /// Plan bounding box.
    fn bounds(&self) -> ([f32; 2], [f32; 2]) {
        let (ax, az) = (self.a[0], self.a[1]);
        let half = self.query_half();
        let ex = (ax * half[0]).abs() + (az * half[1]).abs();
        let ez = (az * half[0]).abs() + (ax * half[1]).abs();
        ([self.c[0] - ex, self.c[1] - ez], [self.c[0] + ex, self.c[1] + ez])
    }
}

/// A tile's decals packed for the GPU: the records (2 vec4 each) and the cell grid
/// (32 x 32 cells of 4 u32: eight u16 local indices, 0xffff empty).
pub struct TileDecals {
    pub records: Vec<[f32; 4]>,
    pub cells: Vec<[u32; 4]>,
    /// The street-life decals' own cells (street_life.rs; `cc0::LIFE_GRID_VEC4`), the
    /// same layout; empty when the tile has none (as without `--street-life`).
    pub life_cells: Vec<[u32; 4]>,
    pub count: usize,
    pub dropped: usize,
}

fn hash(a: u32, b: u32) -> f32 {
    let mut h = a.wrapping_mul(0x9e37_79b1) ^ b.wrapping_mul(0x85eb_ca77).rotate_left(13);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.0
}

/// The street dimensions the placement reads, from the California street
/// standards table (`caMetric`). Zero where the table cannot be read (the
/// rules that need it place nothing).
#[derive(Clone, Copy, Debug, Default)]
pub struct Standards {
    /// `parking-stall-desirable-size` length: the parking lanes' stall pitch.
    pub stall_length_m: f64,
    /// `curb-height-sf-standard`: the kerb-face grime's reach (cc0.wgsl).
    pub curb_height_m: f64,
    /// `line-width-local` (4-6 in), its middle: the width the worn-paint scan's own stripe is drawn at (cc0.wgsl).
    pub line_width_m: f64,
    /// `no-parking-crosswalk-daylighting` approach side (20 ft): the red kerb at a corner (weathering).
    pub daylighting_m: f64,
    /// `no-parking-fire-hydrant` (15 ft): the red kerb either side of a hydrant.
    pub hydrant_m: f64,
}

pub fn standards() -> Standards {
    static S: OnceLock<Standards> = OnceLock::new();
    *S.get_or_init(|| {
        let Some(t) = eo_data::DataPaths::discover().ok().and_then(|p| eo_data::CaStandards::load(&p).ok()) else {
            return Standards::default();
        };
        Standards {
            stall_length_m: t.metric_key("parking-stall-desirable-size", "length").unwrap_or(0.0),
            curb_height_m: t.metric("curb-height-sf-standard").unwrap_or(0.0),
            line_width_m: match (t.metric_key("line-width-local", "min"), t.metric_key("line-width-local", "max")) {
                (Ok(a), Ok(b)) => (a + b) / 2.0,
                _ => 0.0,
            },
            daylighting_m: t.metric_key("no-parking-crosswalk-daylighting", "approachSide").unwrap_or(0.0),
            hydrant_m: t.metric("no-parking-fire-hydrant").unwrap_or(0.0),
        }
    })
}

/// Where people wait and walk most: the surveyed transit stops (the parking
/// export's `busStops`, the stop survey the JS game reads) and the shopfronts
/// eo-app hands over (`set_points`), on a 32 m grid; and the surveyed storm
/// drains (eo-app, `set_points`) by street tile.
pub struct Hotspots {
    cell: f64,
    stops: std::collections::HashMap<(i32, i32), Vec<[f64; 2]>>,
    shops: std::collections::HashMap<(i32, i32), Vec<[f64; 2]>>,
    drains: std::collections::HashMap<(i32, i32), Vec<[f64; 2]>>,
    hydrants: std::collections::HashMap<(i32, i32), Vec<[f64; 2]>>,
    pub stop_count: usize,
    pub shop_count: usize,
    pub drain_count: usize,
}

/// A stop draws gum within this reach of its point; a shopfront within this of its walk.
pub const STOP_REACH_M: f64 = 40.0;
pub const SHOP_REACH_M: f64 = 18.0;

static POINTS: OnceLock<(Vec<[f64; 2]>, Vec<[f64; 2]>)> = OnceLock::new();

/// eo-app, once, before any street tile cooks: the shopfronts (the ring
/// points of buildings whose record names a walk-in use) and the surveyed
/// storm-drain inlets, in world metres.
pub fn set_points(shops: Vec<[f64; 2]>, drains: Vec<[f64; 2]>) {
    let _ = POINTS.set((shops, drains));
}

impl Hotspots {
    fn grid(points: &[[f64; 2]], cell: f64) -> std::collections::HashMap<(i32, i32), Vec<[f64; 2]>> {
        let mut g: std::collections::HashMap<(i32, i32), Vec<[f64; 2]>> = std::collections::HashMap::new();
        for p in points {
            g.entry(((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32)).or_default().push(*p);
        }
        g
    }

    pub fn get() -> &'static Hotspots {
        static H: OnceLock<Hotspots> = OnceLock::new();
        H.get_or_init(|| {
            let (stops, hydrants): (Vec<[f64; 2]>, Vec<[f64; 2]>) = eo_props::parking_rules::ParkingJs::load().map(|p| (p.bus_stops, p.hydrants)).unwrap_or_default();
            let (shops, drains) = POINTS.get().cloned().unwrap_or_default();
            let cell = 32.0;
            Hotspots {
                cell,
                stops: Self::grid(&stops, cell),
                shops: Self::grid(&shops, cell),
                drains: Self::grid(&drains, eo_street::STREET_TILE_M),
                hydrants: Self::grid(&hydrants, cell),
                stop_count: stops.len(),
                shop_count: shops.len(),
                drain_count: drains.len(),
            }
        })
    }

    fn nearest(g: &std::collections::HashMap<(i32, i32), Vec<[f64; 2]>>, cell: f64, p: [f64; 2], reach: f64) -> f64 {
        let r = (reach / cell).ceil() as i32;
        let (cx, cz) = ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32);
        let mut best = f64::INFINITY;
        for dz in -r..=r {
            for dx in -r..=r {
                if let Some(v) = g.get(&(cx + dx, cz + dz)) {
                    for q in v {
                        best = best.min(((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt());
                    }
                }
            }
        }
        best
    }

    /// The surveyed drains of a street tile and its eight neighbours.
    fn drains_near(&self, key: (i32, i32)) -> impl Iterator<Item = &[f64; 2]> {
        (-1..=1).flat_map(move |dz| (-1..=1).filter_map(move |dx| self.drains.get(&(key.0 + dx, key.1 + dz)))).flatten()
    }

    /// 0..1: how much a footway point draws people (1 at a stop or a shop door).
    pub fn draw(&self, p: [f64; 2]) -> f64 {
        let s = Self::nearest(&self.stops, self.cell, p, STOP_REACH_M);
        let h = Self::nearest(&self.shops, self.cell, p, SHOP_REACH_M);
        (1.0 - s / STOP_REACH_M).max(1.0 - h / SHOP_REACH_M).max(0.0)
    }

    /// The surveyed storm-drain inlets within `reach` of the segment a-b: (place
    /// along it, 0 at a .. 1 at b; lateral distance), nearest first. Stage W2c:
    /// the street-life piles' anchors (street_life.rs `place`).
    pub fn drains_along(&self, a: [f64; 2], b: [f64; 2], reach: f64) -> Vec<(f64, f64)> {
        points_along(&self.drains, eo_street::STREET_TILE_M, a, b, reach)
    }

    /// The surveyed transit stops within `reach` of the segment a-b, as `drains_along`.
    pub fn stops_along(&self, a: [f64; 2], b: [f64; 2], reach: f64) -> Vec<(f64, f64)> {
        points_along(&self.stops, self.cell, a, b, reach)
    }
}

/// The points of a grid (`cell` m) within `reach` of the segment a-b, between its
/// ends: (place along it 0..1, lateral distance), nearest first.
fn points_along(grid: &std::collections::HashMap<(i32, i32), Vec<[f64; 2]>>, cell: f64, a: [f64; 2], b: [f64; 2], reach: f64) -> Vec<(f64, f64)> {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = (dx * dx + dz * dz).max(1e-9);
    let (x0, x1) = (a[0].min(b[0]) - reach, a[0].max(b[0]) + reach);
    let (z0, z1) = (a[1].min(b[1]) - reach, a[1].max(b[1]) + reach);
    let mut out = vec![];
    for cz in (z0 / cell).floor() as i32..=(z1 / cell).floor() as i32 {
        for cx in (x0 / cell).floor() as i32..=(x1 / cell).floor() as i32 {
            for p in grid.get(&(cx, cz)).into_iter().flatten() {
                let t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2;
                if !(0.0..=1.0).contains(&t) {
                    continue;
                }
                let d = ((p[0] - a[0] - dx * t).powi(2) + (p[1] - a[1] - dz * t).powi(2)).sqrt();
                if d <= reach {
                    out.push((t, d));
                }
            }
        }
    }
    out.sort_by(|x, y| x.1.total_cmp(&y.1).then(x.0.total_cmp(&y.0)));
    out
}

/// Travel lanes of a run: (centre u, width) between its lane paint inside the moving carriageway.
fn lanes(world: &StreetWorld, ei: usize) -> (Vec<(f64, f64)>, f64) {
    let e = &world.plan.entries[ei];
    let o = &world.o;
    let half = e.half;
    let lines = &world.lines[ei];
    let parking = lines.iter().filter(|l| l.role == "parking").map(|l| l.u.abs()).fold(f64::NAN, f64::min);
    let moving = if parking.is_finite() { parking } else { (half - o.gutter_width).max(0.5) };
    let mut b: Vec<f64> = lines
        .iter()
        .filter(|l| matches!(l.role, "centre" | "divider" | "edge" | "parking" | "centre-turn-boundary" | "median-edge" | "unpainted-centre" | "cycle-buffer-edge"))
        .map(|l| l.u)
        .filter(|u| u.abs() <= moving + 1e-6)
        .collect();
    b.push(-moving);
    b.push(moving);
    b.sort_by(|x, y| x.partial_cmp(y).unwrap());
    b.dedup_by(|x, y| (*x - *y).abs() < 0.3);
    let mut out = vec![];
    for w in b.windows(2) {
        let width = w[1] - w[0];
        if (2.5..=4.8).contains(&width) {
            out.push(((w[0] + w[1]) / 2.0, width));
        } else if width > 4.8 && lines.iter().all(|l| l.paint == eo_street::paint::Paint::None) {
            // An unpainted carriageway: the planned lane count across it.
            let n = (width / 3.2).round().max(1.0) as usize;
            for k in 0..n {
                out.push((w[0] + width * (k as f64 + 0.5) / n as f64, width / n as f64));
            }
        }
    }
    (out, moving)
}

/// (`--road-wear`, `--pavement-age`) A run's lanes' wear (`DK_LANE`) and its
/// pavement (`DK_SURFACE`) over the stretches that touch its spans
/// `first..last`. The stretches are laid along the whole run from its first
/// station (heading change under 2 degrees, at most 36 m, and broken where a
/// span yields to a junction), so every tile that sees a run lays the same
/// ones; a stretch reaches `RW_OVERLAP_M` into its neighbour at an interior
/// join. A lane's stop end is a run end at a junction approach, or a junction
/// span the stretch stops at, toward which its traffic travels (right-hand
/// traffic: the -n lanes toward the run's end, the +n lanes toward its start;
/// a one-way run's every lane toward its end).
#[allow(clippy::too_many_arguments)]
fn place_lanes(out: &mut Vec<Decal>, world: &StreetWorld, ei: usize, run: u32, lns: &[(f64, f64)], first: usize, last: usize, hot: &Hotspots) {
    let e = &world.plan.entries[ei];
    let g = &world.geoms[ei];
    let n = g.stations.len();
    if n < 2 {
        return;
    }
    let kept = |i: usize| g.keep.get(i).copied().unwrap_or(true);
    let (wear, age_on) = (road_wear() || crate::street::streetscape_look(), pavement_age());
    let mut s0 = 0usize;
    while s0 + 1 < n {
        let mut s1 = s0 + 1;
        if kept(s0) {
            let a0 = &g.stations[s0];
            while s1 + 1 < n {
                let b = &g.stations[s1];
                if a0.tx * b.tx + a0.tz * b.tz < 0.9994 || b.s - a0.s > 36.0 || !kept(s1) {
                    break;
                }
                s1 += 1;
            }
        }
        let (lo, hi) = (s0, s1);
        s0 = s1;
        if hi <= first || lo >= last || !kept(lo) {
            continue;
        }
        let (a, b) = (&g.stations[lo], &g.stations[hi]);
        let len = b.s - a.s;
        if len < 0.5 {
            continue;
        }
        // the run's ends at a junction approach, or a junction span the stretch stops at
        let start_stop = (lo == 0 && e.approach_start.is_some()) || (lo > 0 && !kept(lo - 1));
        let end_stop = (hi + 1 == n && e.approach_end.is_some()) || (hi + 1 < n && !kept(hi));
        // interior joins reach into the neighbour
        let s_lo = if lo > 0 && kept(lo - 1) { a.s - RW_OVERLAP_M } else { a.s };
        let s_hi = if hi + 1 < n && kept(hi) { b.s + RW_OVERLAP_M } else { b.s };
        let (pa, pb) = (a.at(0.0), b.at(0.0));
        let dir = [(pb[0] - pa[0]) / len, (pb[1] - pa[1]) / len];
        let (age, pci) = pavement_at([(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5], dir);
        let seed = hash(run ^ 0x51a7, lo as u32);
        if age_on {
            if let (Some(p), Some(q)) = (at_s(g, s_lo, 0.0), at_s(g, s_hi, 0.0)) {
                push_strip(out, p, q, e.half as f32, rw_pack(DK_SURFACE, age, pci), seed);
            }
        }
        if !wear {
            continue;
        }
        let last_lane = lns.len().saturating_sub(1);
        for (li, &(uc, w)) in lns.iter().enumerate() {
            let toward_end = e.oneway || uc < 0.0;
            let toward_start = !e.oneway && uc > 0.0;
            let mut kind = rw_pack(DK_LANE, age, pci);
            if end_stop && toward_end {
                kind |= RW_STOP_POS;
            }
            if start_stop && toward_start {
                kind |= RW_STOP_NEG;
            }
            let (Some(p), Some(q)) = (at_s(g, s_lo, uc), at_s(g, s_hi, uc)) else { continue };
            // a kerb lane on its traffic's right (where buses pull in) beside a surveyed transit stop
            let kerb = (li == 0 && toward_end) || (li == last_lane && toward_start);
            if kerb && !hot.stops_along(p, q, w * 0.5 + 9.0).is_empty() {
                kind |= RW_BUS;
            }
            push_strip(out, p, q, (w * 0.5) as f32, kind, hash(run ^ 0x1a2e, (lo as u32) << 4 | li as u32));
        }
    }
}

fn push_strip(out: &mut Vec<Decal>, p0: [f64; 2], p1: [f64; 2], half_w: f32, kind: u32, seed: f32) {
    let (dx, dz) = (p1[0] - p0[0], p1[1] - p0[1]);
    let len = (dx * dx + dz * dz).sqrt();
    if len < 0.2 {
        return;
    }
    out.push(Decal {
        c: [((p0[0] + p1[0]) / 2.0) as f32, ((p0[1] + p1[1]) / 2.0) as f32],
        a: [(dx / len) as f32, (dz / len) as f32],
        half: [(len / 2.0) as f32, half_w],
        kind,
        seed,
    });
}

/// The point at arc length `s` and lateral `u` of a run's stations (between
/// stations linearly), or None outside them.
fn at_s(g: &eo_street::mesh::EntryGeom, s: f64, u: f64) -> Option<[f64; 2]> {
    let st = &g.stations;
    if st.len() < 2 || s < st[0].s || s > st[st.len() - 1].s {
        return None;
    }
    let i = st.partition_point(|f| f.s <= s).clamp(1, st.len() - 1);
    let (a, b) = (&st[i - 1], &st[i]);
    let t = if b.s > a.s { (s - a.s) / (b.s - a.s) } else { 0.0 };
    let (p, q) = (a.at(u), b.at(u));
    Some([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t])
}

/// Every decal of the runs with spans in `key` and its neighbours (with the
/// weathering decals when `set_weathering` turned them on, and the street
/// life's when `street_life::set_level` did).
pub fn place(world: &StreetWorld, key: (i32, i32)) -> Vec<Decal> {
    let mut out = place_with(world, key, weathering());
    if garage_floor_decals() {
        extend_garage_decals(key, &mut out);
    }
    if world_decals_enabled() {
        extend_world_decals(key, &mut out);
    }
    let level = crate::street_life::level();
    if level > 0 {
        // street life (`--street-life`): appended after every other decal (none at level 0).
        crate::street_life::place(world, key, &crate::street_life::Context::global(level), &mut out);
    }
    out
}

/// `place`, with the weathering decals (`DK_KERB_PAINT`, `DK_WALK_EDGE`) or
/// without them (then exactly the decals as before; with them the others are
/// the same decals in the same order, the new ones among them).
pub fn place_with(world: &StreetWorld, key: (i32, i32), weather: bool) -> Vec<Decal> {
    let mut spans: Vec<(u32, u32)> = vec![];
    for dz in -1..=1 {
        for dx in -1..=1 {
            if let Some(r) = world.tiles.get(&(key.0 + dx, key.1 + dz)) {
                spans.extend_from_slice(&r.spans);
            }
        }
    }
    spans.sort_unstable();
    spans.dedup();
    let mut out = vec![];
    let o = &world.o;
    let std_ = standards();
    let hot = Hotspots::get();
    // Consecutive spans of one run form a stretch: wheel paths and drip lines merge along it.
    let mut k = 0;
    while k < spans.len() {
        let ei = spans[k].0;
        let mut j = k;
        while j + 1 < spans.len() && spans[j + 1].0 == ei && spans[j + 1].1 == spans[j].1 + 1 {
            j += 1;
        }
        let e = &world.plan.entries[ei as usize];
        let g = &world.geoms[ei as usize];
        let run = eo_street::hash32(&e.id);
        let (lns, moving) = lanes(world, ei as usize);
        let half = e.half;
        // Busier classes wear more (primary .. residential rank).
        let busy = match e.highway.as_str() {
            "primary" | "trunk" | "primary_link" => 1.0f32,
            "secondary" | "secondary_link" => 0.8,
            "tertiary" | "tertiary_link" => 0.6,
            _ => 0.4,
        };
        // (`--road-wear`, `--pavement-age`, `--streetscape-look`) the lanes' wear and the pavement's age, in place of the strips below.
        let ssl_on = crate::street::streetscape_look();
        if road_wear() || pavement_age() || ssl_on {
            place_lanes(&mut out, world, ei as usize, run, &lns, spans[k].1 as usize, spans[j].1 as usize + 1, &hot);
        }
        // Wheel paths and drip lines: one strip per straight stretch (heading change under 2 degrees, at most 36 m).
        let mut s0 = spans[k].1 as usize;
        let last = if road_wear() || ssl_on { s0 } else { spans[j].1 as usize + 1 };
        while s0 < last {
            let mut s1 = s0 + 1;
            let a0 = &g.stations[s0];
            while s1 < last {
                let b = &g.stations[s1];
                if a0.tx * b.tx + a0.tz * b.tz < 0.9994 || b.s - a0.s > 36.0 {
                    break;
                }
                s1 += 1;
            }
            let (a, b) = (&g.stations[s0], &g.stations[s1.min(g.stations.len() - 1)]);
            if g.keep.get(s0).copied().unwrap_or(true) {
                for (li, &(uc, _w)) in lns.iter().enumerate() {
                    let seed = hash(run, (s0 as u32) << 4 | li as u32);
                    for side in [-HALF_TRACK_M, HALF_TRACK_M] {
                        push_strip(&mut out, a.at(uc + side), b.at(uc + side), 0.34, DK_WHEEL, seed);
                    }
                    push_strip(&mut out, a.at(uc), b.at(uc), 0.28, DK_OIL_LINE, seed);
                }
            }
            s0 = s1;
        }
        // Weathering: the corner daylighting's red kerb paint (CVC 22500(n)) on the
        // vehicle approach side of each end with an intersection approach (right-hand
        // traffic: the -n kerb toward the run's end, the +n kerb toward its start; a
        // one-way run's both kerbs at its end), placed with the stretch that holds the end's span.
        if crate::surface_wear::kerb_marks() {
            kerb_marks(&mut out, world, ei as usize, spans[k].1 as usize, spans[j].1 as usize + 1);
        }
        if (weather || ssl_on || crate::surface_wear::kerb_marks()) && std_.daylighting_m > 0.0 {
            if let (Some(f0), Some(f1)) = (g.stations.first(), g.stations.last()) {
                let last_span = g.stations.len().saturating_sub(2) as u32;
                for (at_end, toward) in [(true, e.approach_end.is_some()), (false, e.approach_start.is_some())] {
                    let span = if at_end { last_span } else { 0 };
                    if !toward || span < spans[k].1 || span > spans[j].1 {
                        continue;
                    }
                    let len = std_.daylighting_m.min((f1.s - f0.s) * 0.5);
                    if len < 1.0 {
                        continue;
                    }
                    let (end, dir) = if at_end { (f1.s, -1.0) } else { (f0.s, 1.0) };
                    for (wi, side) in [(0usize, 1.0f64), (1, -1.0)] {
                        let approach = if e.oneway { at_end } else if at_end { side < 0.0 } else { side > 0.0 };
                        if !approach || !(e.walks[wi] >= o.min_sidewalk_width) {
                            continue;
                        }
                        let u = side * (half + 0.05);
                        if let (Some(p), Some(q)) = (at_s(g, end, u), at_s(g, end + dir * len, u)) {
                            // On a bend the kerb line is longer than the centreline: never more than the standard's length.
                            let chord = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
                            let k = if chord > len { len / chord } else { 1.0 };
                            let q = [p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k];
                            push_strip(&mut out, p, q, KERB_PAINT_HALF_M as f32, DK_KERB_PAINT, hash(run ^ 0x6d2b, (at_end as u32) << 1 | wi as u32));
                        }
                    }
                }
            }
        }
        // Tyre tracks braking toward an intersection approach: in the wheel
        // paths of the lanes that travel toward it (right-hand traffic: the -n
        // lanes travel toward the run's end, the +n lanes toward its start; a
        // one-way run's every lane toward its end), a few metres short of it.
        if let (Some(f0), Some(f1)) = (g.stations.first(), g.stations.last()) {
            for (end, toward) in [(f1.s, e.approach_end.is_some()), (f0.s, e.approach_start.is_some())] {
                if !toward {
                    continue;
                }
                let at_end = end > f0.s;
                for (li, &(uc, _)) in lns.iter().enumerate() {
                    let travels = if e.oneway { at_end } else if at_end { uc < 0.0 } else { uc > 0.0 };
                    if !travels {
                        continue;
                    }
                    let salt = (at_end as u32) << 8 | li as u32;
                    if hash(run ^ 0x7ac1, salt) > 0.30 * (0.6 + busy) {
                        continue;
                    }
                    let short = 3.0 + hash(run ^ 0x7ac3, salt) as f64 * 4.0;
                    let len = 5.0 + hash(run ^ 0x7ac5, salt) as f64 * 9.0;
                    let dir = if at_end { -1.0 } else { 1.0 };
                    let (sa, sb) = (end + dir * short, end + dir * (short + len));
                    for (wi, side) in [-HALF_TRACK_M, HALF_TRACK_M].into_iter().enumerate() {
                        if let (Some(p), Some(q)) = (at_s(g, sa, uc + side), at_s(g, sb, uc + side)) {
                            push_strip(&mut out, p, q, (TYRE_WIDTH_M / 2.0) as f32, DK_TYRE, hash(run ^ 0x7ac7, salt << 1 | wi as u32));
                        }
                    }
                }
            }
        }
        // Per span: drips, covers, patches, cracks, footway wear.
        for s in spans[k].1..=spans[j].1 {
            let si = s as usize;
            if si + 1 >= g.stations.len() {
                continue;
            }
            let (a, b) = (&g.stations[si], &g.stations[si + 1]);
            let len = (b.s - a.s).max(0.0);
            if len < 0.5 {
                continue;
            }
            let at = |t: f64, u: f64| -> [f64; 2] {
                let p = a.at(u);
                let q = b.at(u);
                [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]
            };
            let dir = [(b.x - a.x) / len, (b.z - a.z) / len];
            let h = |salt: u32| hash(run ^ salt.wrapping_mul(0x632b_e5ab), s);
            let mut put = |c: [f64; 2], along: f64, across: f64, rot: f64, kind: u32, seed: f32| {
                let (cs, sn) = (rot.cos(), rot.sin());
                let ax = [dir[0] * cs - dir[1] * sn, dir[0] * sn + dir[1] * cs];
                out.push(Decal { c: [c[0] as f32, c[1] as f32], a: [ax[0] as f32, ax[1] as f32], half: [along as f32 / 2.0, across as f32 / 2.0], kind, seed });
            };
            // Parking lanes: per stall, oil drips under the engine and a short pull-in track.
            if moving + 1.6 < half - o.gutter_width && std_.stall_length_m > 1.0 {
                for side in [-1.0f64, 1.0] {
                    let um = side * (moving + (half - o.gutter_width - moving) * 0.5);
                    let n = (len / std_.stall_length_m).floor().max(1.0) as u32;
                    for q in 0..n {
                        let sd = (side > 0.0) as u32;
                        if h(11 + q * 7 + sd) < 0.45 {
                            let t = (q as f64 + 0.5) / n as f64 + (h(19 + q) as f64 - 0.5) * 0.2;
                            put(at(t, um + (h(23 + q) as f64 - 0.5) * 0.8), 0.7 + h(29 + q) as f64 * 0.9, 0.5 + h(31 + q) as f64 * 0.5, h(37 + q) as f64 * 6.28, DK_OIL_SPOT, h(41 + q));
                        }
                        if h(43 + q * 5 + sd) < 0.22 {
                            // Pulled in at a slight angle from the travel lane.
                            let t = (q as f64 + 0.15 + h(47 + q) as f64 * 0.3) / n as f64;
                            let ang = side * (0.08 + h(53 + q) as f64 * 0.12);
                            put(at(t, um - side * 0.4), 1.5 + h(59 + q) as f64 * 1.8, TYRE_WIDTH_M, ang, DK_TYRE, h(61 + q));
                        }
                    }
                }
            }
            // Sewer manholes on a lane centre: one chance per stretch of run.
            let cell = (a.s / MANHOLE_STRETCH_M).floor() as u32;
            let pos = cell as f64 * MANHOLE_STRETCH_M + 8.0 + hash(run, cell ^ 0x5bd1) as f64 * (MANHOLE_STRETCH_M - 16.0);
            if pos >= a.s && pos < b.s && hash(run, cell ^ 0x1b87) < 0.55 && !lns.is_empty() {
                let li = (hash(run, cell ^ 0x2c3d) * lns.len() as f32) as usize % lns.len();
                put(at((pos - a.s) / len, lns[li].0), 0.8, 0.8, hash(run, cell ^ 0x77) as f64 * 6.28, DK_MANHOLE, hash(run, cell ^ 0x99));
            }
            // Utility vault covers beside the kerb.
            if h(63) < 0.06 {
                let side = if h(65) < 0.5 { -1.0 } else { 1.0 };
                put(at(h(67) as f64, side * (half - o.gutter_width - 0.9)), 0.62, 0.62, 0.0, DK_VAULT, h(69));
            }
            // Utility cuts: longitudinal patches and transverse trenches.
            if h(71) < 0.07 * (0.6 + busy) {
                let u = (h(73) as f64 - 0.5) * 2.0 * (moving - 1.0).max(0.5);
                put(at(h(79) as f64, u), 1.4 + h(83) as f64 * 3.2, 0.8 + h(89) as f64 * 1.2, 0.0, DK_PATCH, h(97));
            }
            if h(101) < 0.035 * (0.6 + busy) {
                let u0 = (h(103) as f64 - 0.5) * moving;
                put(at(h(107) as f64, u0), 0.6 + h(109) as f64 * 0.5, (moving * (0.6 + h(113) as f64 * 0.8)).min(2.0 * moving), 0.0, DK_PATCH, h(127));
            }
            // Cracked areas: near the kerbs and in the outer lanes, a few in the middle.
            for q in 0..2u32 {
                if h(131 + q * 17) < 0.22 * (0.5 + busy) {
                    let edge = h(137 + q) < 0.7;
                    let side = if h(139 + q) < 0.5 { -1.0 } else { 1.0 };
                    let u = if edge { side * (moving - 0.6 - h(149 + q) as f64 * 1.2).max(0.0) } else { (h(151 + q) as f64 - 0.5) * moving };
                    let size = 2.0 + h(157 + q) as f64 * 2.4;
                    put(at(h(163 + q) as f64, u), size, size, h(167 + q) as f64 * 6.28, DK_CRACK, h(173 + q));
                }
            }
            // Footways: gum where people wait and walk most, stains, cracked slabs.
            for (wi, side) in [(0usize, 1.0f64), (1, -1.0)] {
                let walk = e.walks[wi];
                if !(walk >= o.min_sidewalk_width) {
                    continue;
                }
                if weather {
                    // Weathering: dirt along the building line, one strip per span on the walk's back
                    // edge (keyed on the span alone, so every tile that sees it places the same strip).
                    put(at(0.5, side * (half + walk)), len, WALK_EDGE_HALF_M * 2.0, 0.0, DK_WALK_EDGE, hash(run ^ 0x3e11, s << 1 | wi as u32));
                }
                let mid = side * (half + walk * 0.5);
                // How much the walk here draws people: a stop or a shop door, else the class alone (a little).
                let draw = hot.draw(at(0.5, mid)) as f32;
                let gum = (draw * (0.55 + 0.45 * busy)).max(0.12 * busy);
                if h(181 + wi as u32) < gum {
                    // The seed carries the field's density (whole part, eighths) and its hash.
                    let dens = (gum * 8.0).round().clamp(1.0, 8.0);
                    put(at(0.5, mid), len, walk * 0.9, 0.0, DK_GUM, dens + h(191 + wi as u32) * 0.999);
                }
                if h(193 + wi as u32) < 0.35 {
                    let u = side * (half + walk * (0.2 + 0.6 * h(197 + wi as u32) as f64));
                    put(at(h(199 + wi as u32) as f64, u), 0.5 + h(211 + wi as u32) as f64 * 1.0, 0.4 + h(223 + wi as u32) as f64 * 0.8, h(227 + wi as u32) as f64 * 6.28, DK_STAIN, h(229 + wi as u32));
                }
                if h(233 + wi as u32) < 0.14 {
                    let u = side * (half + walk * (0.25 + 0.5 * h(239 + wi as u32) as f64));
                    let size = 1.2 + h(241 + wi as u32) as f64 * 1.2;
                    put(at(h(251 + wi as u32) as f64, u), size, size.min(walk), h(257 + wi as u32) as f64 * 6.28, DK_WALK_CRACK, h(263 + wi as u32));
                }
            }
        }
        k = j + 1;
    }
    if crate::pbr_pipeline::wet_optics() {
        for d in world.inlets_near(key) {
            // The existing scan includes a concrete apron surrounding the opening.
            out.push(Decal {
                c: d.opening.map(|v| v as f32),
                a: d.axis.map(|v| v as f32),
                half: [world.o.gutter_width as f32; 2],
                kind: DK_GRATE,
                // For fitted inlets the last channel carries the signed longitudinal grade.
                seed: d.grade as f32,
            });
        }
        return out;
    }
    // Storm-drain inlets at the surveyed points: snapped into the gutter of the
    // nearest kerbed run (its kerb line within 2.5 m of the point), along its heading.
    for p in hot.drains_near(key) {
        let mut best: Option<(f64, [f64; 2], [f64; 2], u32)> = None;
        for &(ei, s) in &spans {
            let e = &world.plan.entries[ei as usize];
            let g = &world.geoms[ei as usize];
            let si = s as usize;
            if si + 1 >= g.stations.len() {
                continue;
            }
            let (a, b) = (&g.stations[si], &g.stations[si + 1]);
            let (dx, dz) = (b.x - a.x, b.z - a.z);
            let l2 = dx * dx + dz * dz;
            if l2 < 1e-6 {
                continue;
            }
            let l = l2.sqrt();
            let t = ((p[0] - a.x) * dx + (p[1] - a.z) * dz) / l2;
            let beyond = if t < 0.0 { -t * l } else if t > 1.0 { (t - 1.0) * l } else { 0.0 };
            let tc = t.clamp(0.0, 1.0);
            let q = [a.x + dx * tc, a.z + dz * tc];
            let u = (p[0] - q[0]) * a.nx + (p[1] - q[1]) * a.nz;
            let wi = if u >= 0.0 { 0 } else { 1 };
            if !(e.walks[wi] >= o.min_sidewalk_width) {
                continue;
            }
            let miss = (u.abs() - e.half).abs() + beyond;
            if miss < 2.5 && best.is_none_or(|bb| miss < bb.0) {
                let uu = u.signum() * (e.half - o.gutter_width * 0.5);
                best = Some((miss, [q[0] + a.nx * uu, q[1] + a.nz * uu], [dx / l, dz / l], eo_street::hash32(&e.id)));
            }
        }
        if let Some((_, c, ax, run)) = best {
            let salt = ((p[0] * 10.0).round() as i64 as u32) ^ ((p[1] * 10.0).round() as i64 as u32).rotate_left(16);
            out.push(Decal { c: [c[0] as f32, c[1] as f32], a: [ax[0] as f32, ax[1] as f32], half: [0.45, 0.45], kind: DK_GRATE, seed: hash(run, salt) });
        }
    }
    out
}

/// Pack the decals that touch `key`'s cells (highest priority first in each cell).
pub fn pack(key: (i32, i32), tile_m: f32, mut decals: Vec<Decal>) -> TileDecals {
    let x0 = key.0 as f32 * tile_m;
    let z0 = key.1 as f32 * tile_m;
    let cell = tile_m / CELLS as f32;
    decals.retain(|d| {
        let (mn, mx) = d.bounds();
        mx[0] >= x0 && mn[0] <= x0 + tile_m && mx[1] >= z0 && mn[1] <= z0 + tile_m
    });
    decals.sort_by_key(|d| d.priority());
    let mut dropped = decals.len().saturating_sub(MAX_DECALS);
    decals.truncate(MAX_DECALS);
    let mut cells = vec![[0xffff_ffffu32; 4]; CELLS * CELLS];
    let mut fill = vec![0usize; CELLS * CELLS];
    // street life (`--street-life`): its decals sort last and take cells of their own.
    let any_life = decals.iter().any(|d| d.priority() >= 8);
    let mut life_cells = if any_life { vec![[0xffff_ffffu32; 4]; CELLS * CELLS] } else { vec![] };
    let mut life_fill = vec![0usize; if any_life { CELLS * CELLS } else { 0 }];
    let mut records = Vec::with_capacity(decals.len() * 2);
    for (i, d) in decals.iter().enumerate() {
        records.push([d.c[0], d.c[1], d.a[0], d.a[1]]);
        records.push([d.half[0], d.half[1], d.kind as f32, d.seed]);
        let life = d.priority() >= 8;
        let (cells, fill) = if life { (&mut life_cells, &mut life_fill) } else { (&mut cells, &mut fill) };
        let (mn, mx) = d.bounds();
        let cx0 = (((mn[0] - x0) / cell).floor().max(0.0) as usize).min(CELLS - 1);
        let cx1 = (((mx[0] - x0) / cell).floor().max(0.0) as usize).min(CELLS - 1);
        let cz0 = (((mn[1] - z0) / cell).floor().max(0.0) as usize).min(CELLS - 1);
        let cz1 = (((mx[1] - z0) / cell).floor().max(0.0) as usize).min(CELLS - 1);
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                // The cell square against the decal's oriented rectangle (separating axes).
                let (cxm, czm) = (x0 + (cx as f32 + 0.5) * cell, z0 + (cz as f32 + 0.5) * cell);
                let q = [cxm - d.c[0], czm - d.c[1]];
                let n = [-d.a[1], d.a[0]];
                let r = cell * 0.5;
                let along = (q[0] * d.a[0] + q[1] * d.a[1]).abs();
                let across = (q[0] * n[0] + q[1] * n[1]).abs();
                let half = d.query_half();
                if along > half[0] + r * (d.a[0].abs() + d.a[1].abs()) || across > half[1] + r * (n[0].abs() + n[1].abs()) {
                    continue;
                }
                let c = cz * CELLS + cx;
                if fill[c] >= CELL_SLOTS {
                    dropped += 1;
                    continue;
                }
                let w = fill[c] / 2;
                let shift = (fill[c] % 2) * 16;
                cells[c][w] = (cells[c][w] & !(0xffff << shift)) | ((i as u32) << shift);
                fill[c] += 1;
            }
        }
    }
    TileDecals { count: decals.len(), records, cells, life_cells, dropped }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runoff_reaches_adjacent_cells_without_enlarging_the_grate() {
        let d = Decal { c: [8.5, 8.5], a: [1.0, 0.0], half: [0.45; 2], kind: DK_GRATE, seed: 0.1 };
        let pack_one = |mask| crate::pbr_pipeline::with_mask(mask, || pack((0, 0), CELLS as f32, vec![d]));
        let dry = pack_one(0);
        let wet = pack_one(crate::pbr_pipeline::BIT_WET_OPTICS);
        assert_eq!(dry.records, wet.records);
        let row = CELLS * 8;
        assert_eq!(dry.cells[row + 9][0], u32::MAX);
        assert_eq!(wet.cells[row + 9][0] & 0xffff, 0);
        assert_eq!(wet.cells[row + 10][0], u32::MAX);
    }

    #[test]
    fn runoff_crosses_tile_boundary_with_the_same_opening_on_both_sides() {
        crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_WET_OPTICS, || {
            // The iron lies entirely in x >= 0. A tile west of the origin still
            // needs the approach, with the original world-space centre and basis.
            let d = Decal { c: [0.72, 8.5], a: [0.96, 0.28], half: [0.45; 2], kind: DK_GRATE, seed: 0.25 };
            let west = pack((-1, 0), CELLS as f32, vec![d]);
            let east = pack((0, 0), CELLS as f32, vec![d]);
            assert_eq!((west.count, east.count), (1, 1));
            assert_eq!(west.records, east.records);
            assert_eq!(west.cells[9 * CELLS - 1][0] & 0xffff, 0);
            assert_eq!(east.cells[8 * CELLS][0] & 0xffff, 0);
            assert_eq!(west.cells[9 * CELLS - 2][0], u32::MAX);
        });
    }

    #[test]
    fn packing_fills_cells_and_orders_by_priority() {
        let d = vec![
            Decal { c: [10.0, 10.0], a: [1.0, 0.0], half: [20.0, 0.3], kind: DK_WHEEL, seed: 0.1 },
            Decal { c: [6.0, 6.0], a: [1.0, 0.0], half: [0.4, 0.4], kind: DK_MANHOLE, seed: 0.2 },
            Decal { c: [500.0, 500.0], a: [1.0, 0.0], half: [1.0, 1.0], kind: DK_CRACK, seed: 0.3 },
        ];
        let t = pack((0, 0), 128.0, d);
        assert_eq!(t.count, 2, "the far decal is not in the tile");
        assert_eq!(t.records.len(), 4);
        // The manhole sorts first (index 0) and owns the cell at (6, 6).
        let c = &t.cells[1 * CELLS + 1];
        assert_eq!(c[0] & 0xffff, 0);
        // The wheel strip crosses cells 0..7 of row 2 (z = 10 m), not row 5.
        assert_ne!(t.cells[2 * CELLS + 7][0], 0xffff_ffff);
        assert_eq!(t.cells[5 * CELLS + 3][0], 0xffff_ffff);
    }

    /// (`--road-wear`, `--pavement-age`) a record's pavement and flags survive
    /// the float the GPU record carries, and the surface sorts before every
    /// other decal while the lanes sort as the wheel strips they replace.
    #[test]
    fn lane_and_surface_records_pack_their_parameters() {
        for (age, pci) in [(Some(0.33f32), Some(100u8)), (Some(31.0), Some(0)), (None, Some(64)), (Some(11.2), None), (None, None), (Some(80.0), Some(100))] {
            let k = rw_pack(DK_LANE, age, pci) | RW_STOP_POS | RW_STOP_NEG | RW_BUS;
            // the shader's decode, `u32(kind + 0.5)` in f32, gives the record back exactly
            assert!(k < 1 << 23, "{k:#x}: past 2^23 an f32 cannot hold the half");
            let back = (k as f32 + 0.5f32) as u32;
            assert_eq!(back, k);
            assert_eq!(back & 255, DK_LANE);
            let (a, p) = rw_unpack(back);
            match (pci, p) {
                (Some(x), Some(y)) => assert!((x.min(100) as i32 - y as i32).abs() <= 1, "{x} -> {y}"),
                (None, None) => {}
                other => panic!("{other:?}"),
            }
            match (age, a) {
                (Some(x), Some(y)) => assert!((x.min(31.0) - y).abs() <= 0.25, "{x} -> {y}"),
                (None, None) => {}
                other => panic!("{other:?}"),
            }
        }
        let surf = Decal { c: [0.0, 0.0], a: [1.0, 0.0], half: [10.0, 8.0], kind: rw_pack(DK_SURFACE, Some(2.0), Some(90)), seed: 0.0 };
        let lane = Decal { c: [0.0, 0.0], a: [1.0, 0.0], half: [10.0, 1.6], kind: rw_pack(DK_LANE, Some(2.0), Some(90)) | RW_BUS, seed: 0.0 };
        let wheel = Decal { c: [0.0, 0.0], a: [1.0, 0.0], half: [10.0, 0.3], kind: DK_WHEEL, seed: 0.0 };
        assert_eq!(surf.priority(), 0);
        assert_eq!(lane.priority(), wheel.priority());
        // the kinds stay clear of the street life's (14, 15)
        assert!(![crate::street_life::DK_LIFE, crate::street_life::DK_COLUMN].contains(&DK_SURFACE));
        assert!(![crate::street_life::DK_LIFE, crate::street_life::DK_COLUMN].contains(&DK_LANE));
    }

    /// The pavement survey at the Folsom Street 800 block (5th to 4th), in
    /// world metres: the 2026 resurfacing, PCI 100.
    #[test]
    fn pavement_at_reads_the_survey_in_world_metres() {
        let s = eo_data::groundscale::scale();
        let (age, pci) = pavement_at([1503.1 * s, -350.2 * s], [0.7099, -0.7041]);
        assert_eq!(pci, Some(100));
        assert!(age.is_some_and(|a| a < 1.0), "{age:?}");
        // far from any street: unknown
        assert_eq!(pavement_at([1.0e6, 1.0e6], [1.0, 0.0]), (None, None));
    }

    #[test]
    fn placement_reads_the_standards_table() {
        // caMetric('parking-stall-desirable-size').length: 24 ft; caMetric('curb-height-sf-standard'): 6 in.
        let s = standards();
        assert!((s.stall_length_m - 7.315).abs() < 1e-3, "{s:?}");
        assert!((s.curb_height_m - 0.152).abs() < 1e-3, "{s:?}");
        // caMetric('line-width-local'): 4-6 in, the middle.
        assert!((s.line_width_m - 0.127).abs() < 1e-3, "{s:?}");
    }

    #[test]
    fn hotspots_draw_people_near_stops() {
        let h = Hotspots::get();
        assert!(h.stop_count > 100, "the stop survey has {} points", h.stop_count);
        // At a stop the draw is 1; far from every stop and shop it is 0.
        let p = eo_props::parking_rules::ParkingJs::load().unwrap().bus_stops[0];
        assert!((h.draw(p) - 1.0).abs() < 1e-9);
        assert_eq!(h.draw([1.0e7, 1.0e7]), 0.0);
    }
}

#[cfg(test)]
mod life_pack_tests {
    use super::*;

    /// The street life's decals go to their own cells, never to the wear decals'.
    #[test]
    fn life_decals_take_their_own_cells() {
        let col = crate::street_life::kind_with(crate::street_life::DK_COLUMN, crate::street_life::Params { tags: 6, deck: true, wall: true, ..Default::default() }.pack());
        let d = vec![
            Decal { c: [10.0, 10.0], a: [1.0, 0.0], half: [20.0, 0.3], kind: DK_WHEEL, seed: 0.1 },
            Decal { c: [6.0, 6.0], a: [1.0, 0.0], half: [1.2, 1.2], kind: col, seed: 5.0 },
        ];
        let t = pack((0, 0), 128.0, d);
        assert_eq!(t.count, 2);
        // the column is record 1; listed in its life cell (1, 1), not in the wear cell there
        let c = 1 * CELLS + 1;
        assert_eq!(t.life_cells[c][0] & 0xffff, 1, "{:x?}", t.life_cells[c]);
        assert_eq!(t.cells[c][0], 0xffff_ffff);
        assert_eq!(t.records[3][2] as u32, col);
    }

    #[test]
    fn garage_floor_decals_pack_roundtrip_and_respect_kill_switch() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        for one_way in [false, true] {
            let k = garage_aisle_kind(one_way);
            assert!(k < 1 << 23);
            assert_eq!((k as f32 + 0.5) as u32, k);
            assert_eq!(k & 255, DK_GARAGE_AISLE);
            assert_eq!((k & GARAGE_AISLE_ONE_WAY) != 0, one_way);
        }
        for (pitch, neg) in [(2.57f64, false), (2.74, true), (3.12, false)] {
            let k = garage_stall_row_kind(pitch, neg);
            assert!(k < 1 << 23);
            let back = (k as f32 + 0.5) as u32;
            assert_eq!(back, k);
            assert_eq!(back & 255, DK_GARAGE_STALL_ROW);
            let got_pitch = ((back >> GARAGE_ROW_PITCH_SHIFT) & 0xfff) as f64 * 0.002;
            assert!((got_pitch - pitch).abs() <= 0.002, "{pitch} -> {got_pitch}");
            assert_eq!((back & GARAGE_ROW_INWARD_NEG) != 0, neg);
        }
        let aisle = Decal { c: [1580.0, -720.0], a: [0.707, -0.707], half: [40.0, 3.8], kind: garage_aisle_kind(false), seed: 0.3 };
        let row = Decal { c: [1585.0, -715.0], a: [0.707, -0.707], half: [30.0, 2.55], kind: garage_stall_row_kind(2.57, false), seed: 0.7 };
        set_garage_decals(vec![aisle, row]);
        let key = ((1580.0f32 / eo_street::STREET_TILE_M as f32).floor() as i32, (-720.0f32 / eo_street::STREET_TILE_M as f32).floor() as i32);
        let mut on = vec![];
        set_garage_floor_decals(true);
        if garage_floor_decals() {
            extend_garage_decals(key, &mut on);
        }
        assert_eq!(on.len(), 2);
        let packed = pack(key, eo_street::STREET_TILE_M as f32, on);
        assert_eq!(packed.count, 2);
        assert!(packed.life_cells.is_empty(), "garage floor decals live in the wear grid, not street life");
        set_garage_floor_decals(false);
        assert!(!garage_floor_decals());
        set_garage_floor_decals(true);
        set_garage_decals(vec![]);
    }

    #[test]
    fn world_decals_pack_y_bands_losslessly_and_isolate_levels() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        for kind in [
            DK_STATION_SCUFF,
            DK_STATION_VAULT_STREAK,
            DK_BRIDGE_DECK_WEAR,
            DK_BRIDGE_JOINT_GRIME,
            DK_BRIDGE_RUST_STREAK,
            DK_PLAZA_PATINA,
        ] {
            for y in [-22.5f32, -17.8, -11.2, -4.8, 3.5, 58.0, 68.5, 84.25, 225.0, 285.5] {
                for band in [WORLD_DECAL_BAND_FLOOR, WORLD_DECAL_BAND_TIGHT, WORLD_DECAL_BAND_WALL, WORLD_DECAL_BAND_TALL] {
                    for alt in [false, true] {
                        let packed = pack_world_decal_kind(kind, y, band, alt);
                        assert!(packed < (1 << 23), "{packed:#x} exceeds 2^23 f32 exact threshold");
                        let gpu_roundtrip = (packed as f32 + 0.5f32) as u32;
                        assert_eq!(gpu_roundtrip, packed, "lossless f32 roundtrip failed");
                        let (k_out, y_out, half_out, alt_out) = unpack_world_decal_kind(gpu_roundtrip);
                        assert_eq!(k_out, kind);
                        assert!((y_out - y).abs() <= WORLD_DECAL_Y_STEP_M * 0.5 + 1e-5, "{y} -> {y_out}");
                        assert!((half_out - world_decal_band_half_m(band)).abs() < 1e-6);
                        assert_eq!(alt_out, alt);
                    }
                }
            }
        }
        // Multi-level Embarcadero (-4.8 concourse vs -11.2 muni vs -17.8 bart) & Bay Bridge (58 vs 68.5)
        // floor bands (+-1.6 m) never overlap!
        let (_, cy, ch, _) = unpack_world_decal_kind(pack_world_decal_kind(DK_STATION_SCUFF, -4.8, WORLD_DECAL_BAND_FLOOR, false));
        let (_, my, mh, _) = unpack_world_decal_kind(pack_world_decal_kind(DK_STATION_SCUFF, -11.2, WORLD_DECAL_BAND_FLOOR, false));
        let (_, by, bh, _) = unpack_world_decal_kind(pack_world_decal_kind(DK_STATION_SCUFF, -17.8, WORLD_DECAL_BAND_FLOOR, false));
        assert!(cy - ch > my + mh, "concourse band must stay disjoint from muni");
        assert!(my - mh > by + bh, "muni band must stay disjoint from bart");

        let d1 = WorldDecal::new([1980.0, -4.8, -1640.0], [1.0, -1.0], [18.0, 2.2], DK_STATION_SCUFF, 0.37)
            .with_band(WORLD_DECAL_BAND_FLOOR)
            .with_intensity(0.875)
            .to_decal();
        let d2 = WorldDecal::new([1980.0, -17.8, -1640.0], [1.0, -1.0], [18.0, 2.2], DK_STATION_VAULT_STREAK, 0.71)
            .with_alt(true)
            .to_decal();
        assert!(d1.priority() <= 2 && d2.priority() <= 2);

        set_world_decals_enabled(true);
        set_world_decals(vec![d1]);
        add_world_decals(vec![d2]);
        assert_eq!(world_decal_count(), 2);
        let key = ((1980.0f32 / eo_street::STREET_TILE_M as f32).floor() as i32, (-1640.0f32 / eo_street::STREET_TILE_M as f32).floor() as i32);
        assert!(has_world_decals_in_tile(key));
        let packed = pack_world_only(key).expect("packed world decals");
        assert_eq!(packed.count, 2);
        assert!(packed.life_cells.is_empty());

        set_world_decals_enabled(false);
        assert!(!has_world_decals_in_tile(key));
        assert!(pack_world_only(key).is_none());
        set_world_decals_enabled(true);
        set_world_decals(vec![]);
        assert_eq!(world_decal_count(), 0);
    }
}
