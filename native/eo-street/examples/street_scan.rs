//! The street geometry scorecard: every street tile of the city, as the
//! game builds it without `--structures` (`street_scan_joined`: as `--play`
//! builds it), against the ground drawn around it.
//!
//! ```sh
//! cargo run --release -p eo-street --example street_scan -- [hits.csv]
//! cargo run --release -p eo-structures --example street_scan_joined -- [hits.csv] [--no-tunnels] [--no-park-widths] [--no-subway] [--no-urban-curb-edges]   # as --play builds it
//! EO_SCAN_STEP=16 cargo run --release -p eo-street --example street_scan      # a sample: about 1 tile in 16, by key
//! cargo run --release -p eo-street --example street_scan -- --streetscape [hits.csv]   # the global street creator
//! ```
//!
//! `--streetscape` (both examples) builds the street as eo-app's
//! `--streetscape` does (`streetscape_switches`): the global street creator's
//! near level (`eo-streetscape`, its Phase I topology built with the city's
//! buildings), its look's real paving and Market Street's brick, the far and
//! coarse levels the default builder's (`--streetscape-far-lod` off).
//!
//! `EO_SCAN_STEP=N` keeps the street tiles whose key hashes to 0 mod N
//! (`sample_keys`: splitmix64 of the packed key), about 1 in N, and the
//! 3+-leg junctions in them: a tile is in or out by its own key, whatever
//! other tiles exist, so two builds (plain and joined, before and after a
//! change) measure the same tiles where both have them.
//!
//! The drawn ground is the 8 m carpet (`StreetWorld::carpet_y`) and, with the
//! street ground on (eo-street `ground`), the street ground's triangle where
//! `ground_overlay` draws one (`StreetWorld::overlay_height`).
//!
//! Counts, over the walkable paving (carriageway, kerb top, walk, ramp):
//!
//!   floating     paving more than 1 m (and 3 m) over the drawn ground under it (with
//!                the street ground on, the ground is not drawn under the paving: this
//!                is the 8 m carpet there; `cliff edge` is what shows)
//!   off survey   paving more than 3 m over (or under) the surveyed ground: a street
//!                standing on a fill (or in a cut) the survey does not hold
//!   poking       drawn ground more than 5 cm over the paving (ground showing through)
//!   steep road   carriageway steeper than `STEEP_ROAD` (SF's steepest street is 0.315)
//!   steep walk   walk steeper than `STEEP_WALK` (45 degrees: a stair drawn as a walk)
//!   tilted road  carriageway whose fall across the street (along the gradient of
//!                the distance to its kerb line) passes the urban superelevation
//!                maximum (`superelevation-emax-urban`, 35-45 mph: no city street
//!                leans more across its width); the gutter pan included (as drawn it
//!                falls (gutterDepth + crossSlope x gutterWidth) / gutterWidth to the
//!                kerb, printed, under the maximum: a gutter over it is a defect)
//!   tilted walk  walk whose fall across it passes the SF constructed maximum
//!                (`sidewalk-cross-slope-sf` constructedMax)
//!   tilt coverage the carriageway and walk the tilt rows look at, split so the
//!                parts add up: measured; no kerb distance (`TileMesh::kerb` -1:
//!                junction pads, corner walks, brick walks, frontage, driveway
//!                aprons, lots, anything drawn without one); slivers (a plan edge
//!                under `MIN_PLAN_EDGE_M`, or no plan area); skewed (the kerb
//!                distance changing under `KERB_GRADIENT_MIN` per metre over it)
//!   cliff edge   a paving edge standing more than 2 m over the open ground 0.6 m past it
//!                (edges within `TILE_BORDER_M` of the tile's border line left out, as
//!                since 2026-11-27: the gate's measure)
//!   seam steps   a paving edge (one walkable triangle along it, its own level not
//!                carrying on `SEAM_CONTINUE_M` past it) with other paving
//!                `SEAM_PROBE_M` past it lower than the edge's own level carried
//!                out there by more than the seam step (`seam_step_m`, from the
//!                standards), and no kerb face along it spanning both levels: a step
//!                down from one run's paving to another's (or between two
//!                overlapping pieces of one corner). Counted from the upper side only
//!                (the lip), so a step is counted once whichever tiles are measured;
//!                the edge's own level is its midpoint height with its triangle's
//!                slope across the edge (held to `STEEP_ROAD`), or flat for a sliver
//!                (a triangle narrower than `MIN_PLAN_EDGE_M` across the edge); edges
//!                of wider triangles steeper than `STEEP_WALK` (banks, faces) are not
//!                judged (their length printed)
//!   pits         open ground (no paving, no building within 2 m) drawn more than 2 m
//!                under the surveyed ground (the elevation grid and the carpet's lift)
//!   sunken gaps  open ground enclosed by paving (within 4 m in 7 of 8 directions)
//!                drawn more than 15 cm under the paving round it: a hole in a junction
//!   overlaps     on a 2 m grid, two walkable surfaces at one point (`paved_layers`:
//!                paint is not walkable, so not there): stacked (0.2-4 m apart, the
//!                top over any lower), and between neighbouring surfaces a thin slab
//!                (the junction paint lift to 20 cm: a walk lying on another road at
//!                kerb height) or a coplanar overlap (under the junction paint lift,
//!                `junctionPaintLift`: a z-fight the resolver left); a kerb top over
//!                the carriageway in the thin band is a raised kerb solid (a bike
//!                lane's island, `--bikeways`: drawn solid on the carriageway by
//!                design), its own row; the thin bands only where both surfaces still
//!                cover the point `DOUBLE_COVER_PROBE_M` to each side (a kerb top
//!                beside its gutter, two triangles of one surface, meet along an
//!                edge: not two at a point). Each also per km2 of the level's own
//!                cover on the same grid (grid points with any walkable surface,
//!                4 m2 each), so the levels' rates compare
//!   far, coarse  the same overlaps on the levels the player sees past about
//!                220 m (`far_tile_mesh`) and 1.2 km (`coarse_tile_mesh`), each
//!                level's own walkable triangles of the 3 x 3 tiles round a tile
//!                rasterised on its 2 m grid (`paved_layers` knows the near level only)
//!   junctions    3+-leg junctions whose paving stands more than 1 m (2 m) over
//!                the drawn ground within 6 m of the node
//!   junction pads on a 1 m grid over the hull of each 3+-leg junction's approach
//!                mouths: stacked paving (two walkable surfaces more than 20 cm apart
//!                at one point), holes (no paving inside the pad's own ring), steps
//!                (the carriageway's top breaking from its slope: a second difference
//!                over 1 m either side of more than 25 cm), roll (the carriageway's
//!                local slope between neighbouring points, steps and overlaps aside, over the
//!                steepest approach's grade plus the urban superelevation maximum:
//!                a pad leaning or twisting past its approaches; its area over the
//!                union of the pads' 1 m cells, so overlapping pads count once), lean
//!                (the least-squares plane of the pad's carriageway, steps and
//!                overlaps aside, falling across its main approach, the highest
//!                class then the widest, by more than the urban superelevation
//!                maximum: the main street's cross-section not carried through)
//!
//! Optional CSV of every hit (kind, x, z, y, magnitude, area or edge length, layer;
//! overlaps and seam steps: upper layer * 16 + lower or other layer).

#[allow(unused_imports)]
use eo_data::{City, DataPaths, ElevationGrid};
#[allow(unused_imports)]
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain, TileMesh};
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The steep road row's floor, rise over run: past SF's steepest street
/// (0.315, Filbert and 22nd Street), so only a carriageway no street in the
/// city has (a run drawn up a wall or a bank) counts. The seam-step probe
/// carries an edge's own level out at no steeper than this.
const STEEP_ROAD: f64 = 0.40;
/// The steep walk row's floor, rise over run: 45 degrees, a stair drawn as a
/// walk. A seam edge on a triangle steeper than this is not judged (an apron
/// shoulder or clip crumb standing on edge has no level to carry out).
const STEEP_WALK: f64 = 1.0;
/// The thin-slab band's top, and the stacked-paving band's floor (the
/// scorecard's stack row since 2026-11-27): a slab thinner than this (a walk
/// on another road at kerb height, 0.1524 m) passes for one surface's relief
/// from afar.
const THIN_SLAB_M: f64 = 0.2;
/// The stacked-paving band's top: a grade separation stands more than this
/// over the street under it (the stack row since 2026-11-27).
const GRADE_SEPARATION_M: f64 = 4.0;
/// A thin slab or coplanar overlap counts only where both surfaces still
/// cover the point this far to each side along both axes: two triangles of
/// one surface (or a kerb top and its gutter, a vertical face between them)
/// both hold a point on their shared edge, but either side of it only one
/// does. Far under the 2 m grid, far over f32 crumbs at city coordinates.
const DOUBLE_COVER_PROBE_M: f64 = 0.05;
/// A triangle with a plan edge shorter than this is a sliver (a 2 mm apron
/// shoulder, a clip crumb, a seam gore's tip): too short to take a slope
/// across, or to probe past for a seam step.
const MIN_PLAN_EDGE_M: f64 = 0.05;
/// The tilt rows take a triangle's "across" from its kerb distance, which
/// grows one metre per metre across a run's carriageway and walk (|grad k| =
/// 1): under half that, the distance barely changes over the triangle (a
/// strip skewed along the kerb line) and its across is not the street's.
const KERB_GRADIENT_MIN: f64 = 0.5;
/// How far past a paving edge the seam-step probe looks for other paving:
/// past f32 crumbs and the gap a clip leaves along a seam, inside the
/// narrowest strip a run draws beside it.
const SEAM_PROBE_M: f64 = 0.3;
/// The cliff-edge row leaves out paving edges this close to their tile's
/// border line (its rule since 2026-11-27, kept: the geometry gate holds that
/// measure). The near meshes are not clipped at the border (a span belongs to
/// one tile and reaches past it), so the seam steps judge every edge.
const TILE_BORDER_M: f64 = 0.2;
/// A paving edge whose own level carries on this far past it (paving within
/// the seam step of its level) lies inside one surface: a fan edge the 1 mm
/// lattice does not pair (the coincident-surface cutter's sub-millimetre
/// vertices), or a hairline crack in it; not a seam. Narrower than any kerb
/// top, so a kerb's own edges still stop there.
const SEAM_CONTINUE_M: f64 = 0.05;
/// A kerb face closes a paving edge when its triangles pass within this of the
/// edge's midpoint in plan, their heights there spanning both levels (within
/// the seam step): f32 rounding at city coordinates, not a gap.
const FACE_TOUCH_M: f64 = 0.02;
/// The length of approach over which its grade into a junction is taken (the
/// run's datum from its mouth to this far out): about two car lengths, the
/// stretch a pad has to blend into.
const APPROACH_GRADE_REACH_M: f64 = 10.0;
/// The far and coarse levels' walkable triangles held at once (tiles per
/// level), for the 3 x 3 tiles round each one measured: past it, the tiles
/// more than two columns from the one being measured are let go.
const LEVEL_CACHE_TILES: usize = 4096;

/// The scorecard's tolerances that come from the street's own options or the
/// standards (`Tol::of`), not literals.
#[derive(Clone, Copy, Debug)]
pub struct Tol {
    /// Two walkable surfaces closer than this at one point are one level drawn
    /// twice (a z-fight): the junction paint lift (street-options
    /// `junctionPaintLift`), the widest window in which the overlap resolver
    /// (`pavement_overlap`, `finish_paving`) treats two surfaces as one level
    /// and cuts the lesser.
    pub coplanar_m: f64,
    /// A seam step: other paving past an edge more than this under the edge's
    /// own level carried out there. The highest change in level CBC 11B allows
    /// without a ramp (`door-threshold-height-max`, 1/2 in) plus how far two
    /// surfaces meeting at SF's steepest allowed grade break (the curb ramp's
    /// bottom landing, `curb-ramp-bottom-landing-sf` maxAlgebraicSlopeDiff)
    /// part over `SEAM_PROBE_M`: under it, a crown or cross fall meeting
    /// another; over it, a break a foot or a wheel feels.
    pub seam_step_m: f64,
    /// `superelevation-emax-urban` (35-45 mph): the most a city street leans across its width.
    pub emax: f64,
    /// `sidewalk-cross-slope-sf` constructedMax.
    pub walk_cross_max: f64,
    /// The gutter pan's fall to the kerb as drawn (street-options
    /// (gutterDepth + crossSlope x gutterWidth) / gutterWidth, `cross_section_y`).
    pub pan_fall: f64,
}

impl Tol {
    pub fn of(w: &StreetWorld) -> Self {
        let ca = eo_data::CaStandards::load(&DataPaths::discover().unwrap()).unwrap();
        let o = &w.o;
        Tol {
            coplanar_m: o.junction_paint_lift,
            seam_step_m: ca.metric("door-threshold-height-max").unwrap() + SEAM_PROBE_M * ca.metric_key("curb-ramp-bottom-landing-sf", "maxAlgebraicSlopeDiff").unwrap(),
            emax: ca.metric_key("superelevation-emax-urban", "designSpeed35to45").unwrap(),
            walk_cross_max: ca.metric_key("sidewalk-cross-slope-sf", "constructedMax").unwrap(),
            pan_fall: (o.gutter_depth + o.cross_slope * o.gutter_width) / o.gutter_width.max(1e-6),
        }
    }
}

/// The street tiles `EO_SCAN_STEP=step` keeps: those whose key hashes to 0
/// mod `step` (splitmix64 of the key packed as (x as u32) << 32 | (z as u32)),
/// about 1 in `step`, each in or out by its own key alone; every tile for
/// `step` 0 or 1.
pub fn sample_keys(keys: &[(i32, i32)], step: usize) -> Vec<(i32, i32)> {
    keys.iter().copied().filter(|&k| step <= 1 || key_hash(k) % step as u64 == 0).collect()
}

/// splitmix64 of a tile key packed into a u64.
pub fn key_hash(k: (i32, i32)) -> u64 {
    let mut z = ((k.0 as u32 as u64) << 32 | k.1 as u32 as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Clone, Copy)]
struct Hit {
    kind: &'static str,
    x: f32,
    z: f32,
    y: f32,
    mag: f32,
    size: f32,
    layer: u8,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Tot {
    pub paving_m2: f64,
    pub floating1_m2: f64,
    pub floating3_m2: f64,
    pub over_survey3_m2: f64,
    pub under_survey3_m2: f64,
    pub poking_m2: f64,
    pub steep_road_m2: f64,
    pub steep_walk_m2: f64,
    pub tilt_road_m2: f64,
    pub tilt_walk_m2: f64,
    /// the carriageway and walk the tilt rows look at, and of it (adding up
    /// to it): measured, no kerb distance (unmeasured), slivers, skewed
    pub tilt_base_m2: f64,
    pub tilt_measured_m2: f64,
    pub tilt_unmeasured_m2: f64,
    pub tilt_sliver_m2: f64,
    pub tilt_skewed_m2: f64,
    pub edges_m: f64,
    pub cliff2_m: f64,
    /// paving edges with other paving past them lower by more than the seam
    /// step, no kerb face spanning both (m, counted from the upper side)
    pub seam_step_m: f64,
    /// paving edges the seam steps do not judge: their triangle under
    /// `MIN_PLAN_EDGE_M` across them, or steeper than `STEEP_WALK` (m)
    pub seam_unjudged_m: f64,
    pub open_m2: f64,
    pub pit2_m2: f64,
    pub stack_m2: f64,
    /// near level, 2 m grid: points with any walkable surface (4 m2 each), the
    /// overlap rows' denominator as `far_cover_m2` is the far rows'
    pub near_cover_m2: f64,
    /// near level, 2 m grid: neighbouring surfaces under the paint lift apart,
    /// the paint lift to 20 cm apart, a kerb top over another surface in that band
    pub coplanar_m2: f64,
    pub slab_m2: f64,
    pub kerb_solid_m2: f64,
    /// far level, 2 m grid: drawn, coplanar, thin slab, stacked, raised kerb solids
    pub far_cover_m2: f64,
    pub far_coplanar_m2: f64,
    pub far_slab_m2: f64,
    pub far_stack_m2: f64,
    pub far_kerb_solid_m2: f64,
    /// coarse level, 2 m grid: drawn, coplanar, thin slab, stacked, raised kerb solids
    pub coarse_cover_m2: f64,
    pub coarse_coplanar_m2: f64,
    pub coarse_slab_m2: f64,
    pub coarse_stack_m2: f64,
    pub coarse_kerb_solid_m2: f64,
    pub sunk_m2: f64,
}

impl Tot {
    fn add(&mut self, t: &Tot) {
        self.paving_m2 += t.paving_m2;
        self.floating1_m2 += t.floating1_m2;
        self.floating3_m2 += t.floating3_m2;
        self.over_survey3_m2 += t.over_survey3_m2;
        self.under_survey3_m2 += t.under_survey3_m2;
        self.poking_m2 += t.poking_m2;
        self.steep_road_m2 += t.steep_road_m2;
        self.steep_walk_m2 += t.steep_walk_m2;
        self.tilt_road_m2 += t.tilt_road_m2;
        self.tilt_walk_m2 += t.tilt_walk_m2;
        self.tilt_base_m2 += t.tilt_base_m2;
        self.tilt_measured_m2 += t.tilt_measured_m2;
        self.tilt_unmeasured_m2 += t.tilt_unmeasured_m2;
        self.tilt_sliver_m2 += t.tilt_sliver_m2;
        self.tilt_skewed_m2 += t.tilt_skewed_m2;
        self.edges_m += t.edges_m;
        self.cliff2_m += t.cliff2_m;
        self.seam_step_m += t.seam_step_m;
        self.seam_unjudged_m += t.seam_unjudged_m;
        self.open_m2 += t.open_m2;
        self.pit2_m2 += t.pit2_m2;
        self.stack_m2 += t.stack_m2;
        self.near_cover_m2 += t.near_cover_m2;
        self.coplanar_m2 += t.coplanar_m2;
        self.slab_m2 += t.slab_m2;
        self.kerb_solid_m2 += t.kerb_solid_m2;
        self.far_cover_m2 += t.far_cover_m2;
        self.far_coplanar_m2 += t.far_coplanar_m2;
        self.far_slab_m2 += t.far_slab_m2;
        self.far_stack_m2 += t.far_stack_m2;
        self.far_kerb_solid_m2 += t.far_kerb_solid_m2;
        self.coarse_cover_m2 += t.coarse_cover_m2;
        self.coarse_coplanar_m2 += t.coarse_coplanar_m2;
        self.coarse_slab_m2 += t.coarse_slab_m2;
        self.coarse_stack_m2 += t.coarse_stack_m2;
        self.coarse_kerb_solid_m2 += t.coarse_kerb_solid_m2;
        self.sunk_m2 += t.sunk_m2;
    }
}

/// The scorecard of a set of street tiles and the 3+-leg junctions in them
/// (`measure`): the paving's totals, the junctions' counts, every hit.
pub struct Card {
    pub t: Tot,
    pub tiles: usize,
    /// 3+-leg junctions measured; over the drawn ground >1 m, >2 m
    pub junctions: usize,
    pub junction_over1: usize,
    pub junction_over2: usize,
    /// junction pads: junctions with stacked paving, holes, carriageway steps, and their sums (m2, m2, m)
    pub junction_stack: usize,
    pub junction_hole: usize,
    pub junction_step: usize,
    pub junction_stack_m2: f64,
    pub junction_hole_m2: f64,
    pub junction_step_m: f64,
    /// junction pads whose carriageway's local slope passes the steepest
    /// approach's grade plus the urban superelevation maximum, and the pads
    /// over it (m2: the union of the pads' 1 m cells); pads whose
    /// least-squares plane falls across their main approach by more than the
    /// urban superelevation maximum
    pub junction_roll: usize,
    pub junction_roll_m2: f64,
    pub junction_lean: usize,
    /// the tolerances the card was measured with
    pub tol: Tol,
    pairs: Vec<(String, f64)>,
    hits: Vec<Hit>,
}

fn drawn_ground(w: &StreetWorld, x: f64, z: f64) -> f64 {
    let c = w.carpet_y(x, z);
    match w.overlay_height(x, z) {
        Some(o) => c.max(o),
        None => c,
    }
}

/// The switches a street world is built with, one line: the eo-street ones
/// (those `--play` turns on that default off, and the repairs it keeps on),
/// the street ground's openings over the subway stairwells (`--subway`,
/// `eo_street::ground_openings`), and the build's own: the park's surveyed
/// carriageway widths (`StreetCity::load_with_park_widths`) and the
/// structures' joins with or without tunnels (`street_scan_joined`; None:
/// no `--structures`). (Pavement repairs, `--no-pavement-repairs`, has no
/// reader before a build.)
pub fn switch_line(park_widths: bool, structures: Option<bool>) -> String {
    use eo_street::options as o;
    let on = |b: bool| if b { "on" } else { "off" };
    format!(
        "street switches: tapers {}, bikeways {}, bike lane green {}, survey parking {}, midblock crossings {}, market brick {}, streetscape {} (far lod {}, auto merge {}, real paving {}, sidewalk blend {}, driveway cuts {}, switchbacks {}, level sections {}, close kerbs {}, apron ownership {}, verge banks {}, paint over {}), urban curb edges {}; pad cap hull {}, far walk yield {}, road seams {}, junction ground {}, street ground {}, front walk floor {}, one ground {}; subway openings {} ({} rings); park widths {}; structures {}",
        on(o::tapers()),
        on(o::bikeways()),
        on(o::bike_lane_green()),
        on(o::survey_parking()),
        on(o::midblock()),
        on(o::market_brick()),
        on(o::streetscape()),
        on(o::streetscape_far_lod()),
        on(o::auto_merge_gaps()),
        on(o::real_paving()),
        on(o::sidewalk_blend()),
        on(o::driveway_cuts()),
        on(o::switchback_streets()),
        on(o::streetscape_level_sections()),
        on(o::streetscape_close_kerbs()),
        on(o::streetscape_apron_ownership()),
        on(o::streetscape_verge_banks()),
        on(o::streetscape_paint_over()),
        on(o::urban_curb_edges()),
        on(o::pad_cap_hull()),
        on(o::far_walk_yield()),
        on(eo_street::seams::road_seams()),
        on(eo_street::mesh::junction_ground()),
        on(eo_street::ground::street_ground_on()),
        on(eo_street::grounding::front_walk_floor()),
        on(eo_data::one_ground::on()),
        on(!eo_street::ground_openings().is_empty()),
        eo_street::ground_openings().len(),
        on(park_widths),
        match structures {
            None => "off".to_string(),
            Some(t) => format!("on (tunnels {})", on(t)),
        },
    )
}

/// `--streetscape` on the command line (`--no-streetscape` after it wins).
pub fn streetscape_arg() -> bool {
    std::env::args().rev().find_map(|a| match a.as_str() {
        "--streetscape" => Some(true),
        "--no-streetscape" => Some(false),
        _ => None,
    }).unwrap_or(false)
}

/// Set what eo-app's `--streetscape` sets for the street (eo-app main.rs,
/// before any world is built: `streetscape()`, and the street look it turns
/// on unless `--no-streetscape-look`: `real_paving_in`, `market_brick_in`;
/// the rest at their defaults: `--streetscape-far-lod` off, `--auto-merge`
/// on, `--sidewalk-blend`, `--driveway-cuts`, `--switchback-streets` off).
/// Off: the defaults eo-app keeps without it. Call before
/// `StreetOptions::load`, which reads them.
pub fn streetscape_switches(on: bool) {
    use eo_street::options as o;
    o::set_streetscape(on);
    o::set_streetscape_far_lod(false);
    o::set_auto_merge_gaps(true);
    o::set_sidewalk_blend(false);
    o::set_driveway_cuts(false);
    o::set_switchback_streets(false);
    o::set_real_paving(on);
    if on {
        o::set_market_brick(true);
    }
    // the street fixes' switches, as eo-app reads them (on unless `--no-<name>` is last)
    let last = |name: &str| {
        let (yes, no) = (format!("--{name}"), format!("--no-{name}"));
        std::env::args().rev().find(|a| *a == yes || *a == no).map(|a| a == yes)
    };
    o::set_pad_cap_hull(last("pad-cap-hull").unwrap_or(false));
    o::set_far_walk_yield(last("far-walk-yield").unwrap_or(true));
    o::set_streetscape_level_sections(last("streetscape-level-sections").unwrap_or(true));
    o::set_streetscape_close_kerbs(last("streetscape-close-kerbs").unwrap_or(true));
    o::set_streetscape_apron_ownership(last("streetscape-apron-ownership").unwrap_or(true));
    o::set_streetscape_verge_banks(last("streetscape-verge-banks").unwrap_or(false));
    o::set_streetscape_paint_over(last("streetscape-paint-over").unwrap_or(true));
}

/// eo-app `streets::spawn`'s step after the street world is built under
/// `--streetscape`: the global creator's Phase I topology built with the
/// city's buildings (otherwise built lazily without them by the first tile).
pub fn streetscape_topology(w: &StreetWorld, city: &City) {
    if w.o.streetscape {
        let t = std::time::Instant::now();
        w.prebuild_streetscape_topology(Some(city));
        println!("streetscape: Phase I topology in {:.1} s", t.elapsed().as_secs_f64());
    }
}

#[allow(dead_code)]
fn main() {
    // `EO_ONE_GROUND=1`: the one ground (eo-data `one_ground`, opt-in in play; unset: off, as the crate's default)
    eo_street::StreetOptions::publish_street_fill().unwrap();
    eo_data::one_ground::set(std::env::var("EO_ONE_GROUND").is_ok_and(|v| v == "1"));
    streetscape_switches(streetscape_arg());
    println!("{}", switch_line(false, None));
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    streetscape_topology(&w, &city);
    scan(&w, std::env::args().skip(1).find(|a| !a.starts_with("--")));
}

/// `EO_SCAN_STEP=N`: measure the street tiles `sample_keys` keeps (about 1 in
/// N, by key) and only the junctions in them (default 1: every tile, every
/// junction).
fn scan_step() -> usize {
    std::env::var("EO_SCAN_STEP").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1)
}

/// The scorecard of street world `w` (printed; every hit to the CSV at `out`).
/// (eo-structures `street_scan_joined` runs it on the street as `--play`
/// builds it.) With `EO_SCAN_STEP` over 1, a sample: the tiles whose key
/// hashes to 0 mod N (`sample_keys`) and the junctions in them.
#[allow(dead_code)]
pub fn scan(w: &StreetWorld, out: Option<String>) {
    let step = scan_step();
    let card = if step > 1 {
        let all = w.tile_keys();
        let keys = sample_keys(&all, step);
        println!("sample (EO_SCAN_STEP={step}): the street tiles whose key hashes to 0 mod {step} ({} of {}) and the 3+-leg junctions in them", keys.len(), all.len());
        measure(w, &keys, true)
    } else {
        measure(w, &w.tile_keys(), false)
    };
    print_card(&card, out);
}

/// The scorecard over the street tiles `keys` and the city's 3+-leg
/// junctions: every one, or with `nodes_in_keys` only those whose node lies
/// in one of the tiles (a sample's own).
pub fn measure(w: &StreetWorld, keys: &[(i32, i32)], nodes_in_keys: bool) -> Card {
    let w = w;
    let keys = keys.to_vec();
    let key_set: std::collections::HashSet<(i32, i32)> = keys.iter().copied().collect();
    let node_here = |p: [f64; 2]| !nodes_in_keys || key_set.contains(&((p[0] / 128.0).floor() as i32, (p[1] / 128.0).floor() as i32));
    let hits: Mutex<Vec<Hit>> = Mutex::new(vec![]);
    let total: Mutex<Tot> = Mutex::new(Tot::default());
    let next = AtomicUsize::new(0);
    let tol = Tol::of(w);
    let (tilt_road, tilt_walk, seam_step) = (tol.emax, tol.walk_cross_max, tol.seam_step_m);
    let (far, coarse) = (LevelCache::new(w, false), LevelCache::new(w, true));
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let (mut local, mut t) = (vec![], Tot::default());
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= keys.len() {
                        break;
                    }
                    let key = keys[i];
                    // the tile's near mesh as `paved_layers` holds it (`tile_mesh`, cached)
                    let m = w.cached_mesh(key);
                    let m: &TileMesh = &m;
                    let (x0, z0) = (key.0 as f64 * 128.0, key.1 as f64 * 128.0);
                    let mut edges: std::collections::HashMap<(u32, u32), (u32, u32)> = std::collections::HashMap::new();
                    // the paving's edges by position (each quad has its own vertices): count, triangle, ends
                    let mut pedges: HashMap<([i64; 3], [i64; 3]), (u32, u32, u32, u32)> = HashMap::new();
                    let (mut tile_base, mut tile_unmeasured) = (0.0f64, 0.0f64);
                    for tri in 0..m.triangles() {
                        let l = m.layers[tri];
                        if !matches!(l, Layer::Carriageway | Layer::Sidewalk | Layer::CurbTop | Layer::Ramp) {
                            continue;
                        }
                        let ix = [m.indices[3 * tri], m.indices[3 * tri + 1], m.indices[3 * tri + 2]];
                        let p: Vec<[f64; 3]> = ix.iter().map(|&k| m.positions[k as usize].map(|v| v as f64)).collect();
                        let (u, v) = ([p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]], [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]]);
                        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                        if len < 1e-9 {
                            continue;
                        }
                        let area = 0.5 * len;
                        let slope = (n[0] * n[0] + n[2] * n[2]).sqrt() / n[1].abs().max(1e-6);
                        let c = [(p[0][0] + p[1][0] + p[2][0]) / 3.0, (p[0][1] + p[1][1] + p[2][1]) / 3.0, (p[0][2] + p[1][2] + p[2][2]) / 3.0];
                        t.paving_m2 += area;
                        let d = c[1] - drawn_ground(&w, c[0], c[2]);
                        let hit = |kind, mag: f64| Hit { kind, x: c[0] as f32, z: c[2] as f32, y: c[1] as f32, mag: mag as f32, size: area as f32, layer: l as u8 };
                        if d > 1.0 {
                            t.floating1_m2 += area;
                        }
                        if d > 3.0 {
                            t.floating3_m2 += area;
                            local.push(hit("floating", d));
                        }
                        let off = c[1] - (w.ground(c[0], c[2]) + w.terrain.carpet_lift);
                        if off > 3.0 {
                            t.over_survey3_m2 += area;
                        }
                        if off < -3.0 {
                            t.under_survey3_m2 += area;
                        }
                        if d < -0.05 {
                            t.poking_m2 += area;
                            local.push(hit("poking", -d));
                        }
                        if l == Layer::Carriageway && slope > STEEP_ROAD {
                            t.steep_road_m2 += area;
                            local.push(hit("steep_road", slope));
                        }
                        if l != Layer::Carriageway && l != Layer::Ramp && slope > STEEP_WALK {
                            t.steep_walk_m2 += area;
                            local.push(hit("steep_walk", slope));
                        }
                        // the fall across the street: the plan gradient of the height along
                        // the plan gradient of the distance to the kerb line (`TileMesh::kerb`).
                        // The gutter pan is judged with the rest: as drawn it falls
                        // `tol.pan_fall` to the kerb, under the maximum.
                        if matches!(l, Layer::Carriageway | Layer::Sidewalk) {
                            t.tilt_base_m2 += area;
                            tile_base += area;
                            let kv = ix.map(|k| m.kerb.get(k as usize).copied().unwrap_or(-1.0) as f64);
                            let shortest = (0..3).map(|e| (p[(e + 1) % 3][0] - p[e][0]).hypot(p[(e + 1) % 3][2] - p[e][2])).fold(f64::MAX, f64::min);
                            let (du, dv) = ([u[0], u[2]], [v[0], v[2]]);
                            let det = du[0] * dv[1] - du[1] * dv[0];
                            if kv.iter().any(|&k| k < 0.0) {
                                // pads, corner walks, brick walks, frontage, aprons, lots: no kerb distance
                                t.tilt_unmeasured_m2 += area;
                                tile_unmeasured += area;
                            } else if shortest < MIN_PLAN_EDGE_M || det.abs() <= 1e-6 {
                                // a sliver: a short plan edge, or no plan area (a triangle on edge)
                                t.tilt_sliver_m2 += area;
                            } else {
                                let grad = |a: f64, b: f64| [(a * dv[1] - b * du[1]) / det, (b * du[0] - a * dv[0]) / det];
                                let gk = grad(kv[1] - kv[0], kv[2] - kv[0]);
                                let gy = grad(u[1], v[1]);
                                let kl = gk[0].hypot(gk[1]);
                                if kl <= KERB_GRADIENT_MIN {
                                    // skewed: the kerb distance barely changes over it, its across is not the street's
                                    t.tilt_skewed_m2 += area;
                                } else {
                                    t.tilt_measured_m2 += area;
                                    let cross = ((gy[0] * gk[0] + gy[1] * gk[1]) / kl).abs();
                                    if l == Layer::Carriageway && cross > tilt_road {
                                        t.tilt_road_m2 += area;
                                        local.push(hit("tilted_road", cross));
                                    }
                                    if l == Layer::Sidewalk && cross > tilt_walk {
                                        t.tilt_walk_m2 += area;
                                        local.push(hit("tilted_walk", cross));
                                    }
                                }
                            }
                        }
                        for e in 0..3 {
                            let (a, b) = (ix[e], ix[(e + 1) % 3]);
                            let k = if a < b { (a, b) } else { (b, a) };
                            edges.entry(k).or_insert((0, tri as u32)).0 += 1;
                            let (qa, qb) = (pos_key(m.positions[a as usize]), pos_key(m.positions[b as usize]));
                            let pk = if qa < qb { (qa, qb) } else { (qb, qa) };
                            pedges.entry(pk).or_insert((0, tri as u32, a, b)).0 += 1;
                        }
                    }
                    if tile_unmeasured > 0.0 {
                        local.push(Hit { kind: "tilt_unmeasured", x: (x0 + 64.0) as f32, z: (z0 + 64.0) as f32, y: 0.0, mag: (tile_unmeasured / tile_base) as f32, size: tile_unmeasured as f32, layer: 255 });
                    }
                    // open ground (no paving, no building within 2 m), on a 4 m grid:
                    // the drawn ground more than 2 m under the surveyed ground is a pit.
                    let mut gz = z0 + 2.0;
                    while gz < z0 + 128.0 {
                        let mut gx = x0 + 2.0;
                        while gx < x0 + 128.0 {
                            let near_building = (0..8).any(|q| {
                                let a = q as f64 * std::f64::consts::FRAC_PI_4;
                                w.buildings.contains(gx + 2.0 * a.cos(), gz + 2.0 * a.sin())
                            }) || w.buildings.contains(gx, gz);
                            if !near_building && w.paved_heights(gx, gz).is_empty() {
                                t.open_m2 += 16.0;
                                let real = w.ground(gx, gz) + w.terrain.carpet_lift;
                                let dug = real - drawn_ground(&w, gx, gz);
                                if dug > 2.0 {
                                    t.pit2_m2 += 16.0;
                                    local.push(Hit { kind: "pit", x: gx as f32, z: gz as f32, y: real as f32, mag: dug as f32, size: 16.0, layer: 255 });
                                }
                            }
                            gx += 4.0;
                        }
                        gz += 4.0;
                    }
                    // stacked paving anywhere, on a 2 m grid: two walkable surfaces 0.2-4 m
                    // apart at one point (a grade separation stands more than 4 m over).
                    // (and each point's top paving, for the sunken gaps below)
                    let mut tops = vec![f64::NAN; 64 * 64];
                    let mut gz = z0 + 1.0;
                    while gz < z0 + 128.0 {
                        let mut gx = x0 + 1.0;
                        while gx < x0 + 128.0 {
                            let ls = w.paved_layers(gx, gz);
                            if let Some(top) = ls.iter().map(|q| q.0).reduce(f64::max) {
                                tops[(((gz - z0) / 2.0) as usize) * 64 + ((gx - x0) / 2.0) as usize] = top;
                                t.near_cover_m2 += 4.0;
                            }
                            if ls.len() >= 2 {
                                if let Some((top, low)) = stack_pair(&ls) {
                                    t.stack_m2 += 4.0;
                                    local.push(Hit { kind: "stack", x: gx as f32, z: gz as f32, y: top.0 as f32, mag: (top.0 - low.0) as f32, size: 4.0, layer: top.1 as u8 * 16 + low.1 as u8 });
                                }
                                // the thin bands: neighbouring surfaces, both covering the point
                                for band in Band::ALL {
                                    if let Some((up, lo)) = double_cover(&|x, z| w.paved_layers(x, z), gx, gz, &ls, band, &tol) {
                                        *match band {
                                            Band::Coplanar => &mut t.coplanar_m2,
                                            Band::Slab => &mut t.slab_m2,
                                            Band::KerbSolid => &mut t.kerb_solid_m2,
                                        } += 4.0;
                                        local.push(Hit { kind: band.kind(0), x: gx as f32, z: gz as f32, y: up.0 as f32, mag: (up.0 - lo.0) as f32, size: 4.0, layer: up.1 as u8 * 16 + lo.1 as u8 });
                                    }
                                }
                            }
                            gx += 2.0;
                        }
                        gz += 2.0;
                    }
                    // sunken gaps: open ground enclosed by paving (paving within 4 m in 7 of
                    // 8 directions: a sliver between two pavings, a hole in a junction)
                    // drawn more than 15 cm under the paving round it.
                    for j in 0..64usize {
                        for i in 0..64usize {
                            if !tops[j * 64 + i].is_nan() {
                                continue;
                            }
                            let (mut hit, mut sum) = (0, 0.0);
                            for (di, dj) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)] {
                                for k in 1..=2 {
                                    let (ii, jj) = (i as i32 + di * k, j as i32 + dj * k);
                                    if !(0..64).contains(&ii) || !(0..64).contains(&jj) {
                                        break;
                                    }
                                    let y = tops[jj as usize * 64 + ii as usize];
                                    if !y.is_nan() {
                                        hit += 1;
                                        sum += y;
                                        break;
                                    }
                                }
                            }
                            if hit >= 7 {
                                let (gx, gz) = (x0 + 1.0 + 2.0 * i as f64, z0 + 1.0 + 2.0 * j as f64);
                                let depth = sum / hit as f64 - drawn_ground(&w, gx, gz);
                                if depth > 0.15 {
                                    t.sunk_m2 += 4.0;
                                    local.push(Hit { kind: "sunken_gap", x: gx as f32, z: gz as f32, y: (sum / hit as f64) as f32, mag: depth as f32, size: 4.0, layer: 255 });
                                }
                            }
                        }
                    }
                    for (&(a, b), &(n, tri)) in &edges {
                        if n != 1 {
                            continue;
                        }
                        let (pa, pb) = (m.positions[a as usize], m.positions[b as usize]);
                        let (mx, my, mz) = ((pa[0] + pb[0]) as f64 / 2.0, (pa[1] + pb[1]) as f64 / 2.0, (pa[2] + pb[2]) as f64 / 2.0);
                        let el = ((pb[0] - pa[0]) as f64).hypot((pb[2] - pa[2]) as f64);
                        if el < 0.3 || (mx - x0).abs() < TILE_BORDER_M || (mx - x0 - 128.0).abs() < TILE_BORDER_M || (mz - z0).abs() < TILE_BORDER_M || (mz - z0 - 128.0).abs() < TILE_BORDER_M {
                            continue;
                        }
                        let ix = [m.indices[3 * tri as usize], m.indices[3 * tri as usize + 1], m.indices[3 * tri as usize + 2]];
                        let cx = ix.iter().map(|&k| m.positions[k as usize][0] as f64).sum::<f64>() / 3.0;
                        let cz = ix.iter().map(|&k| m.positions[k as usize][2] as f64).sum::<f64>() / 3.0;
                        let (mut ox, mut oz) = (-((pb[2] - pa[2]) as f64), (pb[0] - pa[0]) as f64);
                        let ol = ox.hypot(oz);
                        (ox, oz) = (ox / ol, oz / ol);
                        if (cx - mx) * ox + (cz - mz) * oz > 0.0 {
                            (ox, oz) = (-ox, -oz);
                        }
                        let (qx, qz) = (mx + ox * 0.6, mz + oz * 0.6);
                        t.edges_m += el;
                        if !w.paved_heights(qx, qz).is_empty() {
                            continue;
                        }
                        let drop = my - drawn_ground(&w, qx, qz);
                        if drop > 2.0 {
                            t.cliff2_m += el;
                            local.push(Hit { kind: "cliff_edge", x: mx as f32, z: mz as f32, y: my as f32, mag: drop as f32, size: el as f32, layer: m.layers[tri as usize] as u8 });
                        }
                    }
                    // seam steps: a paving edge (one walkable triangle along it, by
                    // position) with other paving just past it lower than its own
                    // level carried out there, and no kerb face along it spanning
                    // both levels. Counted from the upper side (the lip) only, so
                    // one step is one hit whichever tiles are measured. Every edge
                    // of the tile's own mesh is judged (the mesh is not clipped at
                    // the tile's border, and no other tile holds its spans).
                    let mut faces: Option<Faces> = None;
                    for &(n, tri, a, b) in pedges.values() {
                        if n != 1 {
                            continue;
                        }
                        let (pa, pb) = (m.positions[a as usize].map(|v| v as f64), m.positions[b as usize].map(|v| v as f64));
                        let (mx, my, mz) = ((pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0, (pa[2] + pb[2]) / 2.0);
                        let el = (pb[0] - pa[0]).hypot(pb[2] - pa[2]);
                        if el < MIN_PLAN_EDGE_M {
                            continue;
                        }
                        let tp = [0, 1, 2].map(|k| m.positions[m.indices[3 * tri as usize + k] as usize].map(|v| v as f64));
                        // the triangle's width across the edge (twice its plan area over the
                        // edge's length) and its slope: a sliver (an apron shoulder, a clip
                        // crumb) has no reliable slope to carry out, so it is judged flat
                        // from the edge's midpoint; a wide triangle steeper than a walk is
                        // a bank or face, not paving, and is left unjudged
                        let (u, v) = ([tp[1][0] - tp[0][0], tp[1][1] - tp[0][1], tp[1][2] - tp[0][2]], [tp[2][0] - tp[0][0], tp[2][1] - tp[0][1], tp[2][2] - tp[0][2]]);
                        let nrm = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                        let (width, tri_slope) = (nrm[1].abs() / el, nrm[0].hypot(nrm[2]) / nrm[1].abs().max(1e-12));
                        let sliver = width < MIN_PLAN_EDGE_M;
                        if !sliver && tri_slope > STEEP_WALK {
                            t.seam_unjudged_m += el;
                            continue;
                        }
                        let (cx, cz) = ((tp[0][0] + tp[1][0] + tp[2][0]) / 3.0, (tp[0][2] + tp[1][2] + tp[2][2]) / 3.0);
                        let (mut ox, mut oz) = (-(pb[2] - pa[2]) / el, (pb[0] - pa[0]) / el);
                        if (cx - mx) * ox + (cz - mz) * oz > 0.0 {
                            (ox, oz) = (-ox, -oz);
                        }
                        // the edge's own level `d` past it: its midpoint's height, carried out at
                        // its triangle's slope across the edge held to `STEEP_ROAD` (flat for a sliver)
                        let across = if sliver {
                            0.0
                        } else {
                            let Some(out1) = plane_at(&tp, mx + ox, mz + oz) else {
                                t.seam_unjudged_m += el;
                                continue;
                            };
                            (out1 - my).clamp(-STEEP_ROAD, STEEP_ROAD)
                        };
                        // the paving `d` past the edge nearest the edge's own level there: (height off it, layer)
                        let nearest_at = |d: f64| -> Option<(f64, Layer)> {
                            let (qx, qz, own) = (mx + ox * d, mz + oz * d, my + across * d);
                            w.paved_layers(qx, qz).into_iter().filter(|q| is_paving(q.1)).map(|q| (q.0 - own, q.1)).min_by(|a, b| a.0.abs().total_cmp(&b.0.abs()))
                        };
                        // the edge's own level carrying on just past it: inside one surface
                        if nearest_at(SEAM_CONTINUE_M).is_some_and(|(dy, _)| dy.abs() <= seam_step) {
                            continue;
                        }
                        let Some((dy, ol)) = nearest_at(SEAM_PROBE_M) else { continue };
                        // the lip only: the other paving lower (its foot, looking up, is the same step)
                        if dy >= -seam_step || dy <= -GRADE_SEPARATION_M {
                            continue;
                        }
                        if faces.get_or_insert_with(|| Faces::near(w, key)).closes(mx, mz, [my + dy, my], seam_step) {
                            continue;
                        }
                        t.seam_step_m += el;
                        local.push(Hit { kind: "seam_step", x: mx as f32, z: mz as f32, y: my as f32, mag: dy as f32, size: el as f32, layer: m.layers[tri as usize] as u8 * 16 + ol as u8 });
                    }
                    // the far and coarse levels: the same overlap bands on each
                    // level's own walkable triangles, rasterised on the tile's 2 m grid
                    for (lv, cache) in [(1usize, &far), (2usize, &coarse)] {
                        let meshes: Vec<Arc<Vec<Tri>>> = (-1..=1).flat_map(|j| (-1..=1).map(move |i| (key.0 + i, key.1 + j))).map(|k| cache.get(k, key)).collect();
                        let g = LevelGrid::build(&meshes, key);
                        // drawn, coplanar, thin slab, raised kerb solid, stacked (m2)
                        let mut lt = [0.0f64; 5];
                        for j in 0..64usize {
                            for i in 0..64usize {
                                let (gx, gz) = (x0 + 1.0 + 2.0 * i as f64, z0 + 1.0 + 2.0 * j as f64);
                                let ls = g.at(gx, gz);
                                if ls.is_empty() {
                                    continue;
                                }
                                lt[0] += 4.0;
                                if ls.len() < 2 {
                                    continue;
                                }
                                if let Some((top, low)) = stack_pair(&ls) {
                                    lt[4] += 4.0;
                                    local.push(Hit { kind: STACK_KINDS[lv], x: gx as f32, z: gz as f32, y: top.0 as f32, mag: (top.0 - low.0) as f32, size: 4.0, layer: top.1 as u8 * 16 + low.1 as u8 });
                                }
                                for (b, band) in Band::ALL.into_iter().enumerate() {
                                    if let Some((up, lo)) = double_cover(&|x, z| g.at(x, z), gx, gz, &ls, band, &tol) {
                                        lt[1 + b] += 4.0;
                                        local.push(Hit { kind: band.kind(lv), x: gx as f32, z: gz as f32, y: up.0 as f32, mag: (up.0 - lo.0) as f32, size: 4.0, layer: up.1 as u8 * 16 + lo.1 as u8 });
                                    }
                                }
                            }
                        }
                        let dst = if lv == 1 {
                            [&mut t.far_cover_m2, &mut t.far_coplanar_m2, &mut t.far_slab_m2, &mut t.far_kerb_solid_m2, &mut t.far_stack_m2]
                        } else {
                            [&mut t.coarse_cover_m2, &mut t.coarse_coplanar_m2, &mut t.coarse_slab_m2, &mut t.coarse_kerb_solid_m2, &mut t.coarse_stack_m2]
                        };
                        for (d, v) in dst.into_iter().zip(lt) {
                            *d += v;
                        }
                    }
                }
                hits.lock().unwrap().extend(local);
                total.lock().unwrap().add(&t);
            });
        }
    });
    // junctions
    let (mut n_all, mut j1, mut j2) = (0usize, 0usize, 0usize);
    for n in &w.plan.nodes {
        if n.approaches.len() < 3 || !node_here(n.position) {
            continue;
        }
        n_all += 1;
        let (x, z) = (n.position[0], n.position[1]);
        let mut gap = f64::MIN;
        for q in 0..9 {
            let (px, pz) = if q == 8 { (x, z) } else {
                let a = q as f64 * std::f64::consts::FRAC_PI_4;
                (x + a.cos() * 6.0, z + a.sin() * 6.0)
            };
            if let Some(top) = w.paved_heights(px, pz).into_iter().reduce(f64::max) {
                gap = gap.max(top - drawn_ground(&w, px, pz));
            }
        }
        if gap > 1.0 {
            j1 += 1;
            hits.lock().unwrap().push(Hit { kind: "junction", x: x as f32, z: z as f32, y: 0.0, mag: gap as f32, size: n.approaches.len() as f32, layer: 0 });
        }
        if gap > 2.0 {
            j2 += 1;
        }
    }
    // junction surfaces: a 1 m grid over each 3+-leg junction's pad (the hull of
    // its approaches' mouths): stacked paving, holes, steps in the carriageway.
    let (mut j_stack, mut j_hole, mut j_step, mut stack_m2, mut hole_m2, mut step_m) = (0usize, 0usize, 0usize, 0.0f64, 0.0f64, 0.0f64);
    let nodes: Vec<usize> = (0..w.plan.nodes.len()).filter(|&i| w.plan.nodes[i].approaches.len() >= 3 && node_here(w.plan.nodes[i].position)).collect();
    let jn = AtomicUsize::new(0);
    let jres: Mutex<Vec<JRes>> = Mutex::new(vec![]);
    let pairs: Mutex<std::collections::BTreeMap<String, f64>> = Mutex::new(Default::default());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let k = jn.fetch_add(1, Ordering::Relaxed);
                if k >= nodes.len() {
                    break;
                }
                let n = &w.plan.nodes[nodes[k]];
                let mut hull: Vec<[f64; 2]> = vec![];
                // the pad's own ring (mesh.rs `emit_node`): each approach's mouth
                // section, then the corner path's kerb-line stations to the next
                let mut ring: Vec<[f64; 2]> = vec![];
                // (`seams`) a slip merging alongside a through leg has no mouth in the pad, no corner either side
                let merge = |i: usize| n.approaches.get(i).is_some_and(|a| a.merge_trim.is_some() && eo_street::seams::road_seams());
                for (i, app) in n.approaches.iter().enumerate() {
                    let f = eo_street::plan::approach_end_frame(&w.plan.entries, app);
                    for u in [-app.half, app.half] {
                        hull.push(f.at(u));
                    }
                    let sgn = if app.at_start { 1.0 } else { -1.0 };
                    if !merge(i) {
                        for lat in w.o.section_offsets(app.half) {
                            ring.push(f.at(sgn * lat));
                        }
                    }
                    if let Some(path) = n.paths.get(i).filter(|p| !merge(p.a) && !merge(p.b)) {
                        let last = path.stations.len().saturating_sub(1);
                        for (q, st) in path.stations.iter().enumerate() {
                            if q != 0 && q != last {
                                ring.push([st.x, st.z]);
                            }
                        }
                    }
                }
                let hull = convex_hull(hull);
                if hull.len() < 3 || ring.len() < 3 {
                    continue;
                }
                let (mut x0, mut x1, mut z0, mut z1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
                for p in &hull {
                    x0 = x0.min(p[0]);
                    x1 = x1.max(p[0]);
                    z0 = z0.min(p[1]);
                    z1 = z1.max(p[1]);
                }
                let nx = ((x1 - x0).ceil() as usize).max(1);
                let nz = ((z1 - z0).ceil() as usize).max(1);
                let mut top = vec![f64::NAN; (nx + 1) * (nz + 1)];
                // (roll, lean) points with two surfaces at least the paint lift apart: the top is not one surface's
                let mut twice = vec![false; (nx + 1) * (nz + 1)];
                let (mut st, mut ho, mut sp) = (0.0, 0.0, 0.0);
                for j in 0..=nz {
                    for i in 0..=nx {
                        let (x, z) = (x0 + i as f64, z0 + j as f64);
                        if !in_hull(&hull, x, z) {
                            continue;
                        }
                        let hs = w.paved_heights(x, z);
                        if hs.is_empty() {
                            // a hole only inside the pad's own ring (the hull's
                            // corners past the kerb returns are walk or open ground)
                            if in_ring(&ring, x, z) {
                                ho += 1.0;
                            }
                            continue;
                        }
                        let (lo, hi) = hs.iter().fold((f64::MAX, f64::MIN), |a, &h| (a.0.min(h), a.1.max(h)));
                        twice[j * (nx + 1) + i] = hi - lo >= tol.coplanar_m;
                        if hi - lo > THIN_SLAB_M {
                            st += 1.0;
                            let ls = w.paved_layers(x, z);
                            let top = ls.iter().cloned().fold((f64::MIN, Layer::Carriageway), |a, b| if b.0 > a.0 { b } else { a });
                            let bot = ls.iter().cloned().fold((f64::MAX, Layer::Carriageway), |a, b| if b.0 < a.0 { b } else { a });
                            *pairs.lock().unwrap().entry(format!("{:?} over {:?}", top.1, bot.1)).or_insert(0.0) += 1.0;
                        }
                        if w.paved_layer_at(x, z) == Some(Layer::Carriageway) {
                            top[j * (nx + 1) + i] = hi;
                        }
                    }
                }
                // a step: the carriageway's top breaking from its own slope (the
                // second difference over 1 m either side more than 25 cm), not a grade
                let mut stepm = vec![false; (nx + 1) * (nz + 1)];
                for j in 0..=nz {
                    for i in 0..=nx {
                        let b = top[j * (nx + 1) + i];
                        if b.is_nan() {
                            continue;
                        }
                        for (di, dj) in [(1usize, 0usize), (0, 1)] {
                            if i >= di && j >= dj && i + di <= nx && j + dj <= nz {
                                let a = top[(j - dj) * (nx + 1) + i - di];
                                let c = top[(j + dj) * (nx + 1) + i + di];
                                if !a.is_nan() && !c.is_nan() && (a - 2.0 * b + c).abs() > 0.25 {
                                    sp += 1.0;
                                    stepm[j * (nx + 1) + i] = true;
                                    hits.lock().unwrap().push(Hit { kind: "step_at", x: (x0 + i as f64) as f32, z: (z0 + j as f64) as f32, y: b as f32, mag: (a - 2.0 * b + c).abs() as f32, size: 1.0, layer: 0 });
                                }
                            }
                        }
                    }
                }
                // roll: the carriageway's local slope over each 1 m cell (steps and
                // overlapping surfaces aside: their own rows count them) against the
                // steepest approach's grade plus the urban superelevation maximum;
                // the cells over it on the world's 1 m lattice (by centre), so pads
                // that overlap count a cell once
                let limit = n.approaches.iter().map(|a| approach_grade(w, a)).fold(0.0, f64::max) + tilt_road;
                let (mut slope_max, mut over) = (0.0f64, vec![]);
                for j in 0..nz {
                    for i in 0..nx {
                        let ids = [j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i];
                        if ids.iter().any(|&q| top[q].is_nan() || stepm[q] || twice[q]) {
                            continue;
                        }
                        let s = (top[ids[1]] - top[ids[0]]).hypot(top[ids[2]] - top[ids[0]]);
                        slope_max = slope_max.max(s);
                        if s > limit {
                            over.push(((x0 + i as f64 + 0.5).floor() as i64, (z0 + j as f64 + 0.5).floor() as i64));
                        }
                    }
                }
                // lean: the least-squares plane of the pad's carriageway (steps and
                // overlapping surfaces aside, as the roll) falling across its main
                // approach (the highest class, then the widest; a merging slip
                // aside): the main street's cross-section carried through the
                // junction leans no more than a street may
                let fit: Vec<bool> = (0..top.len()).map(|q| !top[q].is_nan() && !stepm[q] && !twice[q]).collect();
                let main = n.approaches.iter().enumerate().filter(|(i, _)| !merge(*i)).map(|(_, a)| a).max_by(|a, b| a.class_rank.cmp(&b.class_rank).then(a.half.total_cmp(&b.half)));
                let (lean, fit_m2) = match (plane_fit(&top, &fit, nx), main) {
                    (Some((g, cnt)), Some(app)) => ((g[0] * -app.u[1] + g[1] * app.u[0]).abs(), cnt as f64),
                    _ => (0.0, 0.0),
                };
                jres.lock().unwrap().push(JRes { node: nodes[k], stack_m2: st, hole_m2: ho, step_m: sp, slope_max, limit, over, lean, fit_m2 });
            });
        }
    });
    let (mut j_roll, mut j_lean) = (0usize, 0usize);
    let mut roll_cells: std::collections::HashSet<(i64, i64)> = Default::default();
    for r in jres.lock().unwrap().iter() {
        let (n, st, ho, sp) = (&w.plan.nodes[r.node], r.stack_m2, r.hole_m2, r.step_m);
        if r.slope_max > r.limit {
            j_roll += 1;
            roll_cells.extend(r.over.iter().copied());
            hits.lock().unwrap().push(Hit { kind: "junction_roll", x: n.position[0] as f32, z: n.position[1] as f32, y: 0.0, mag: r.slope_max as f32, size: r.over.len() as f32, layer: 0 });
        }
        if r.lean > tilt_road {
            j_lean += 1;
            hits.lock().unwrap().push(Hit { kind: "junction_lean", x: n.position[0] as f32, z: n.position[1] as f32, y: 0.0, mag: r.lean as f32, size: r.fit_m2 as f32, layer: 0 });
        }
        if st > 2.0 {
            j_stack += 1;
            hits.lock().unwrap().push(Hit { kind: "junction_stack", x: n.position[0] as f32, z: n.position[1] as f32, y: 0.0, mag: st as f32, size: st as f32, layer: 0 });
        }
        if ho > 2.0 {
            j_hole += 1;
            hits.lock().unwrap().push(Hit { kind: "junction_hole", x: n.position[0] as f32, z: n.position[1] as f32, y: 0.0, mag: ho as f32, size: ho as f32, layer: 0 });
        }
        if sp > 0.0 {
            j_step += 1;
            hits.lock().unwrap().push(Hit { kind: "junction_step", x: n.position[0] as f32, z: n.position[1] as f32, y: 0.0, mag: sp as f32, size: sp as f32, layer: 0 });
        }
        stack_m2 += st;
        hole_m2 += ho;
        step_m += sp;
    }
    let t = total.into_inner().unwrap();
    let mut pv: Vec<(String, f64)> = pairs.into_inner().unwrap().into_iter().collect();
    pv.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    Card {
        t,
        tiles: keys.len(),
        junctions: n_all,
        junction_over1: j1,
        junction_over2: j2,
        junction_stack: j_stack,
        junction_hole: j_hole,
        junction_step: j_step,
        junction_stack_m2: stack_m2,
        junction_hole_m2: hole_m2,
        junction_step_m: step_m,
        junction_roll: j_roll,
        junction_roll_m2: roll_cells.len() as f64,
        junction_lean: j_lean,
        tol,
        pairs: pv,
        hits: hits.into_inner().unwrap(),
    }
}

/// Print a scorecard (and every hit to the CSV at `out`).
#[allow(dead_code)]
pub fn print_card(c: &Card, out: Option<String>) {
    let (t, tol) = (c.t, c.tol);
    let (keys, n_all, j1, j2) = (vec![(); c.tiles], c.junctions, c.junction_over1, c.junction_over2);
    let (j_stack, j_hole, j_step, stack_m2, hole_m2, step_m) = (c.junction_stack, c.junction_hole, c.junction_step, c.junction_stack_m2, c.junction_hole_m2, c.junction_step_m);
    let pct = |a: f64, b: f64| 100.0 * a / b.max(1e-9);
    println!("street ground: {}", if eo_street::ground::street_ground_on() { "on" } else { "off (the 8 m carpet)" });
    println!("tiles {}, paving {:.2} km2, paving edges {:.0} km", keys.len(), t.paving_m2 / 1e6, t.edges_m / 1e3);
    println!("floating over the drawn ground  >1 m {:>9.0} m2   >3 m {:>9.0} m2", t.floating1_m2, t.floating3_m2);
    println!("off the survey >3 m: over {:>9.0} m2   under {:>9.0} m2", t.over_survey3_m2, t.under_survey3_m2);
    println!("ground poking through (>5 cm)       {:>9.0} m2", t.poking_m2);
    println!("steep road (>{STEEP_ROAD:.2})                  {:>9.0} m2", t.steep_road_m2);
    println!("steep walk (>{STEEP_WALK:.1})                   {:>9.0} m2", t.steep_walk_m2);
    println!("tilted road (cross fall > urban emax {:.0} %, gutter pan included: drawn {:.1} %) {:>9.0} m2", 100.0 * tol.emax, 100.0 * tol.pan_fall, t.tilt_road_m2);
    println!("tilted walk (cross fall > SF max {:.1} %)   {:>9.0} m2", 100.0 * tol.walk_cross_max, t.tilt_walk_m2);
    println!(
        "tilt coverage: {:.0} m2 carriageway and walk = measured {:.0} ({:.1} %) + no kerb distance (pads, corners, brick, frontage, aprons, lots) {:.0} ({:.1} %) + slivers {:.0} ({:.1} %) + skewed {:.0} ({:.1} %)",
        t.tilt_base_m2,
        t.tilt_measured_m2,
        pct(t.tilt_measured_m2, t.tilt_base_m2),
        t.tilt_unmeasured_m2,
        pct(t.tilt_unmeasured_m2, t.tilt_base_m2),
        t.tilt_sliver_m2,
        pct(t.tilt_sliver_m2, t.tilt_base_m2),
        t.tilt_skewed_m2,
        pct(t.tilt_skewed_m2, t.tilt_base_m2)
    );
    println!("cliff edges (>2 m)                  {:>9.0} m", t.cliff2_m);
    println!(
        "seam steps (paving {SEAM_PROBE_M} m past an edge >{:.1} cm under its level, the lip only, no kerb face spanning both) {:>9.0} m: {}; not judged (steep triangle) {:.0} m",
        100.0 * tol.seam_step_m,
        t.seam_step_m,
        layer_pairs(&c.hits, "seam_step", 4, "beside"),
        t.seam_unjudged_m
    );
    println!("pits: open ground dug >2 m under the survey {:>9.0} m2 of {:.2} km2 open ground in street tiles", t.pit2_m2, t.open_m2 / 1e6);
    println!("stacked paving (0.2-4 m apart, 2 m grid)  {:>9.0} m2: {}", t.stack_m2, layer_pairs(&c.hits, "stack", 6, "over"));
    let cop = 100.0 * tol.coplanar_m;
    println!("thin slab ({cop:.1}-20 cm apart, both covering, 2 m grid) {:>9.0} m2: {}", t.slab_m2, layer_pairs(&c.hits, "thin_slab", 4, "over"));
    println!("coplanar overlap (<{cop:.1} cm apart, both covering, 2 m grid) {:>9.0} m2: {}", t.coplanar_m2, layer_pairs(&c.hits, "coplanar", 4, "over"));
    println!("raised kerb solids (a kerb top {cop:.1}-20 cm over the carriageway, both covering, 2 m grid: islands by design) {:>9.0} m2: {}", t.kerb_solid_m2, layer_pairs(&c.hits, "kerb_solid", 4, "over"));
    for (name, cover, cop_m2, slab, kerb, stack, kinds) in [
        ("far level (seen past ~220 m)", t.far_cover_m2, t.far_coplanar_m2, t.far_slab_m2, t.far_kerb_solid_m2, t.far_stack_m2, ["far_coplanar", "far_thin_slab", "far_kerb_solid", "far_stack"]),
        ("coarse level (seen past ~1.2 km)", t.coarse_cover_m2, t.coarse_coplanar_m2, t.coarse_slab_m2, t.coarse_kerb_solid_m2, t.coarse_stack_m2, ["coarse_coplanar", "coarse_thin_slab", "coarse_kerb_solid", "coarse_stack"]),
    ] {
        println!(
            "{name}: {:.2} km2 drawn on the 2 m grid; coplanar {cop_m2:.0} m2 ({}), thin slab {slab:.0} m2 ({}), raised kerb solids {kerb:.0} m2 ({}), stacked {stack:.0} m2 ({})",
            cover / 1e6,
            layer_pairs(&c.hits, kinds[0], 2, "over"),
            layer_pairs(&c.hits, kinds[1], 2, "over"),
            layer_pairs(&c.hits, kinds[2], 2, "over"),
            layer_pairs(&c.hits, kinds[3], 2, "over")
        );
    }
    // the levels' overlaps per km2 of each level's own cover on the same 2 m grid
    println!("overlaps per km2 of each level's cover (2 m grid points with any walkable surface, 4 m2 each):");
    println!("  level    cover km2  coplanar  thin slab  kerb solids    stacked   (m2/km2)");
    for (name, cover, row) in [
        ("near", t.near_cover_m2, [t.coplanar_m2, t.slab_m2, t.kerb_solid_m2, t.stack_m2]),
        ("far", t.far_cover_m2, [t.far_coplanar_m2, t.far_slab_m2, t.far_kerb_solid_m2, t.far_stack_m2]),
        ("coarse", t.coarse_cover_m2, [t.coarse_coplanar_m2, t.coarse_slab_m2, t.coarse_kerb_solid_m2, t.coarse_stack_m2]),
    ] {
        let km2 = (cover / 1e6).max(1e-9);
        println!("  {name:<8} {:>9.3} {:>9.0} {:>10.0} {:>12.0} {:>10.0}", cover / 1e6, row[0] / km2, row[1] / km2, row[2] / km2, row[3] / km2);
    }
    println!("sunken gaps (open ground enclosed by paving, >15 cm under it, 2 m grid) {:>9.0} m2", t.sunk_m2);
    println!("junctions (3+ legs) {n_all}: over the ground >1 m {j1}, >2 m {j2}");
    println!("junction stacks by surfaces (m2): {}", c.pairs.iter().take(8).map(|(k, v)| format!("{k} {v:.0}")).collect::<Vec<_>>().join(", "));
    println!("junction pads: stacked paving (>20 cm apart) at {j_stack} junctions ({stack_m2:.0} m2), holes at {j_hole} ({hole_m2:.0} m2), carriageway steps (second difference >25 cm over 1 m) at {j_step} ({step_m:.0} m)");
    println!(
        "junction pad roll (local slope > steepest approach grade + urban emax, steps and overlaps aside, 1 m grid) at {} junctions ({:.0} m2, overlapping pads once); lean (least-squares plane, steps and overlaps aside, falling across the main approach > urban emax {:.0} %) at {}",
        c.junction_roll,
        c.junction_roll_m2,
        100.0 * tol.emax,
        c.junction_lean
    );
    if let Some(path) = out {
        let mut f = std::fs::File::create(&path).unwrap();
        writeln!(f, "kind,x,z,y,mag,size,layer").unwrap();
        for h in &c.hits {
            writeln!(f, "{},{:.2},{:.2},{:.2},{:.3},{:.3},{}", h.kind, h.x, h.z, h.y, h.mag, h.size, h.layer).unwrap();
        }
        println!("wrote {path}");
    }
}

/// The `top` layer pairs of the hits of `kind` by area (or length), largest first.
fn layer_pairs(hits: &[Hit], kind: &str, top: usize, word: &str) -> String {
    let mut by: std::collections::BTreeMap<u8, f64> = Default::default();
    for h in hits.iter().filter(|h| h.kind == kind) {
        *by.entry(h.layer).or_insert(0.0) += h.size as f64;
    }
    let mut by: Vec<(u8, f64)> = by.into_iter().collect();
    by.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let name = |l: u8| ["Carriageway", "CurbFace", "CurbTop", "Sidewalk", "Ramp", "Verge", "Marking", "Ground"].get(l as usize).copied().unwrap_or("?");
    by.iter().take(top).map(|(k, v)| format!("{} {word} {} {v:.0}", name(k / 16), name(k % 16))).collect::<Vec<_>>().join(", ")
}

/// The paving the seam-step probe looks for (`Layer::Verge` banks and the
/// ground fall away from a walk's edge by design).
fn is_paving(l: Layer) -> bool {
    matches!(l, Layer::Carriageway | Layer::Sidewalk | Layer::CurbTop | Layer::Ramp)
}

/// A vertex's position on a 1 mm lattice (edges of two quads drawn from the same stations meet there).
fn pos_key(p: [f32; 3]) -> [i64; 3] {
    p.map(|v| (v as f64 * 1000.0).round() as i64)
}

/// The height of triangle `p`'s plane over (x, z), inside it or not.
fn plane_at(p: &[[f64; 3]; 3], x: f64, z: f64) -> Option<f64> {
    let (a, b, c) = (p[0], p[1], p[2]);
    let det = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
    if det.abs() < 1e-9 {
        return None;
    }
    let wa = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / det;
    let wb = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / det;
    Some(wa * a[1] + wb * b[1] + (1.0 - wa - wb) * c[1])
}

/// A walkable triangle (x, y, z of its three corners) and its layer.
type Tri = ([f32; 9], Layer);

/// The height of triangle `p` over (x, z), if (x, z) is in it (as `SurfaceTile`).
fn tri_height(p: &[f32; 9], x: f64, z: f64) -> Option<f64> {
    let (ax, az, bx, bz, cx, cz) = (p[0] as f64, p[2] as f64, p[3] as f64, p[5] as f64, p[6] as f64, p[8] as f64);
    let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
    if det.abs() < 1e-12 {
        return None;
    }
    let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
    let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
    let wc = 1.0 - wa - wb;
    (wa >= -1e-6 && wb >= -1e-6 && wc >= -1e-6).then(|| wa * p[1] as f64 + wb * p[4] as f64 + wc * p[7] as f64)
}

/// A mesh's walkable triangles.
fn walkable_tris(m: &TileMesh) -> Vec<Tri> {
    m.indices
        .chunks_exact(3)
        .zip(&m.layers)
        .filter(|(_, l)| l.walkable())
        .map(|(t, &l)| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| m.positions[i as usize]);
            ([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]], l)
        })
        .collect()
}

/// The stacked-paving pair at a point (the near row's rule since 2026-11-27):
/// the top surface and the lowest one 0.2-4 m under it.
fn stack_pair(ls: &[(f64, Layer)]) -> Option<((f64, Layer), (f64, Layer))> {
    let top = ls.iter().cloned().fold((f64::MIN, Layer::Carriageway), |a, b| if b.0 > a.0 { b } else { a });
    let low = ls.iter().filter(|q| top.0 - q.0 > THIN_SLAB_M && top.0 - q.0 < GRADE_SEPARATION_M).cloned().fold((f64::MAX, Layer::Carriageway), |a, b| if b.0 < a.0 { b } else { a });
    (low.0 < f64::MAX).then_some((top, low))
}

/// The stacked-paving hits' CSV kinds by level (near, far, coarse).
const STACK_KINDS: [&str; 3] = ["stack", "far_stack", "coarse_stack"];

/// The thin overlap bands between neighbouring surfaces at a point.
#[derive(Clone, Copy)]
enum Band {
    /// under the paint lift (`Tol::coplanar_m`) apart
    Coplanar,
    /// the paint lift to `THIN_SLAB_M` apart, the upper not a kerb top over the carriageway
    Slab,
    /// a kerb top the paint lift to `THIN_SLAB_M` over the carriageway: a
    /// raised kerb solid standing on it (a bike lane's island, `--bikeways`,
    /// drawn on the carriageway by design), not a slab of two runs
    KerbSolid,
}

impl Band {
    const ALL: [Band; 3] = [Band::Coplanar, Band::Slab, Band::KerbSolid];

    /// The band's CSV kind at level `lv` (near, far, coarse).
    fn kind(self, lv: usize) -> &'static str {
        let k = match self {
            Band::Coplanar => ["coplanar", "far_coplanar", "coarse_coplanar"],
            Band::Slab => ["thin_slab", "far_thin_slab", "coarse_thin_slab"],
            Band::KerbSolid => ["kerb_solid", "far_kerb_solid", "coarse_kerb_solid"],
        };
        k[lv]
    }
}

/// The topmost pair of neighbouring surfaces (by height) at a point whose gap is in `band`.
fn band_pair(ls: &[(f64, Layer)], band: Band, tol: &Tol) -> Option<((f64, Layer), (f64, Layer))> {
    let mut v = ls.to_vec();
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
    v.windows(2)
        .find(|p| {
            // only a kerb top over the carriageway is an island by design; a kerb
            // top over a walk or another kerb is a slab of two runs
            let (g, kerb) = (p[0].0 - p[1].0, p[0].1 == Layer::CurbTop && p[1].1 == Layer::Carriageway);
            match band {
                Band::Coplanar => g < tol.coplanar_m,
                Band::Slab => !kerb && (tol.coplanar_m..THIN_SLAB_M).contains(&g),
                Band::KerbSolid => kerb && (tol.coplanar_m..THIN_SLAB_M).contains(&g),
            }
        })
        .map(|p| (p[0], p[1]))
}

/// `band_pair` at (x, z) (surfaces `ls`, from `at`) that holds
/// `DOUBLE_COVER_PROBE_M` to each side along both axes: true double coverage,
/// not two surfaces meeting along an edge through the point.
fn double_cover(at: &dyn Fn(f64, f64) -> Vec<(f64, Layer)>, x: f64, z: f64, ls: &[(f64, Layer)], band: Band, tol: &Tol) -> Option<((f64, Layer), (f64, Layer))> {
    let pair = band_pair(ls, band, tol)?;
    let d = DOUBLE_COVER_PROBE_M;
    for (dx, dz) in [(d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)] {
        band_pair(&at(x + dx, z + dz), band, tol)?;
    }
    Some(pair)
}

/// One street level's walkable triangles (`far_tile_mesh`, `coarse_tile_mesh`)
/// by tile, built once and held while the tiles round them are measured.
struct LevelCache<'a> {
    w: &'a StreetWorld,
    coarse: bool,
    map: Mutex<HashMap<(i32, i32), Arc<Vec<Tri>>>>,
}

impl<'a> LevelCache<'a> {
    fn new(w: &'a StreetWorld, coarse: bool) -> Self {
        Self { w, coarse, map: Mutex::new(HashMap::new()) }
    }

    /// Tile `key`'s triangles at this level (for the tile `at` being measured).
    fn get(&self, key: (i32, i32), at: (i32, i32)) -> Arc<Vec<Tri>> {
        if let Some(t) = self.map.lock().unwrap().get(&key) {
            return t.clone();
        }
        let m = if self.coarse { self.w.coarse_tile_mesh(key) } else { self.w.far_tile_mesh(key) };
        let t = Arc::new(walkable_tris(&m));
        let mut g = self.map.lock().unwrap();
        if g.len() > LEVEL_CACHE_TILES {
            g.retain(|k, _| (k.0 - at.0).abs() <= 2);
        }
        g.insert(key, t.clone());
        t
    }
}

/// One level's walkable triangles over a tile, binned on its 2 m grid (the
/// grid points are the cells' centres).
struct LevelGrid {
    tris: Vec<Tri>,
    cells: Vec<Vec<u32>>,
    x0: f64,
    z0: f64,
}

impl LevelGrid {
    fn build(meshes: &[Arc<Vec<Tri>>], key: (i32, i32)) -> Self {
        let (x0, z0) = (key.0 as f64 * 128.0, key.1 as f64 * 128.0);
        let (mut tris, mut cells) = (vec![], vec![vec![]; 64 * 64]);
        for m in meshes {
            for t in m.iter() {
                let p = &t.0;
                let (lx, hx) = (p[0].min(p[3]).min(p[6]) as f64, p[0].max(p[3]).max(p[6]) as f64);
                let (lz, hz) = (p[2].min(p[5]).min(p[8]) as f64, p[2].max(p[5]).max(p[8]) as f64);
                if hx < x0 || lx > x0 + 128.0 || hz < z0 || lz > z0 + 128.0 {
                    continue;
                }
                let cell = |v: f64, o: f64| (((v - o) / 2.0).floor() as i64).clamp(0, 63) as usize;
                let id = tris.len() as u32;
                tris.push(*t);
                for j in cell(lz, z0)..=cell(hz, z0) {
                    for i in cell(lx, x0)..=cell(hx, x0) {
                        cells[j * 64 + i].push(id);
                    }
                }
            }
        }
        Self { tris, cells, x0, z0 }
    }

    /// Every triangle's height over (x, z) (in the tile), with its layer.
    fn at(&self, x: f64, z: f64) -> Vec<(f64, Layer)> {
        let i = (((x - self.x0) / 2.0).floor() as i64).clamp(0, 63) as usize;
        let j = (((z - self.z0) / 2.0).floor() as i64).clamp(0, 63) as usize;
        self.cells[j * 64 + i]
            .iter()
            .filter_map(|&id| {
                let t = &self.tris[id as usize];
                tri_height(&t.0, x, z).map(|y| (y, t.1))
            })
            .collect()
    }
}

/// The kerb faces (`Layer::CurbFace`) of the near meshes round a tile (all of
/// them: a tile's spans reach past its square), on a 4 m grid.
struct Faces {
    tris: Vec<[[f64; 3]; 3]>,
    cells: HashMap<(i64, i64), Vec<u32>>,
}

impl Faces {
    fn near(w: &StreetWorld, key: (i32, i32)) -> Self {
        let (mut tris, mut cells) = (vec![], HashMap::<(i64, i64), Vec<u32>>::new());
        for dj in -1..=1 {
            for di in -1..=1 {
                let m = w.cached_mesh((key.0 + di, key.1 + dj));
                for (t, l) in m.indices.chunks_exact(3).zip(&m.layers) {
                    if *l != Layer::CurbFace {
                        continue;
                    }
                    let p = [t[0], t[1], t[2]].map(|i| m.positions[i as usize].map(|v| v as f64));
                    let (lx, hx) = (p[0][0].min(p[1][0]).min(p[2][0]) - FACE_TOUCH_M, p[0][0].max(p[1][0]).max(p[2][0]) + FACE_TOUCH_M);
                    let (lz, hz) = (p[0][2].min(p[1][2]).min(p[2][2]) - FACE_TOUCH_M, p[0][2].max(p[1][2]).max(p[2][2]) + FACE_TOUCH_M);
                    let id = tris.len() as u32;
                    tris.push(p);
                    for j in (lz / 4.0).floor() as i64..=(hz / 4.0).floor() as i64 {
                        for i in (lx / 4.0).floor() as i64..=(hx / 4.0).floor() as i64 {
                            cells.entry((i, j)).or_default().push(id);
                        }
                    }
                }
            }
        }
        Self { tris, cells }
    }

    /// Whether a kerb face closes the step at the paving edge (x, z) between
    /// the heights `ys`: its triangles passing within `FACE_TOUCH_M` of (x, z)
    /// in plan stand there over heights that, joined where they meet (gaps
    /// under `tol`), span both of `ys` within `tol`. A face shorter than the
    /// step (a 15 cm kerb at a 1 m drop) leaves it open.
    fn closes(&self, x: f64, z: f64, ys: [f64; 2], tol: f64) -> bool {
        let Some(ids) = self.cells.get(&((x / 4.0).floor() as i64, (z / 4.0).floor() as i64)) else { return false };
        // each touching triangle's height range over (x, z)
        let mut spans: Vec<[f64; 2]> = ids
            .iter()
            .filter_map(|&id| {
                let p = &self.tris[id as usize];
                let (mut lo, mut hi) = (f64::MAX, f64::MIN);
                for e in 0..3 {
                    let (a, b) = (p[e], p[(e + 1) % 3]);
                    let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
                    let l2 = dx * dx + dz * dz;
                    // a vertical edge stands over one plan point: all its heights are there
                    let s = if l2 < 1e-12 { 0.0 } else { (((x - a[0]) * dx + (z - a[2]) * dz) / l2).clamp(0.0, 1.0) };
                    if (a[0] + s * dx - x).hypot(a[2] + s * dz - z) > FACE_TOUCH_M {
                        continue;
                    }
                    let h = if l2 < 1e-12 { [a[1], b[1]] } else { [a[1] + s * (b[1] - a[1]); 2] };
                    lo = lo.min(h[0].min(h[1]));
                    hi = hi.max(h[0].max(h[1]));
                }
                (lo <= hi).then_some([lo, hi])
            })
            .collect();
        spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let (want_lo, want_hi) = (ys[0].min(ys[1]), ys[0].max(ys[1]));
        let mut cur: Option<[f64; 2]> = None;
        for sp in spans {
            cur = match cur {
                Some(c) if sp[0] <= c[1] + tol => Some([c[0], c[1].max(sp[1])]),
                _ => Some(sp),
            };
            let c = cur.unwrap();
            if c[0] <= want_lo + tol && c[1] >= want_hi - tol {
                return true;
            }
        }
        false
    }
}

/// An approach's grade into its junction: its datum's fall over
/// `APPROACH_GRADE_REACH_M` from its mouth (0 where it has no profile).
fn approach_grade(w: &StreetWorld, app: &eo_street::plan::Approach) -> f64 {
    let (Some(g), Some(e)) = (w.geoms.get(app.entry), w.plan.entries.get(app.entry)) else { return 0.0 };
    if g.stations.len() < 2 || g.datums.len() != g.stations.len() {
        return 0.0;
    }
    let s0 = (if app.at_start { app.trim } else { e.length - app.trim }).clamp(0.0, e.length);
    let s1 = (if app.at_start { s0 + APPROACH_GRADE_REACH_M } else { s0 - APPROACH_GRADE_REACH_M }).clamp(0.0, e.length);
    let datum = |s: f64| {
        let k = g.stations.partition_point(|f| f.s < s).clamp(1, g.stations.len() - 1);
        let (a, b) = (&g.stations[k - 1], &g.stations[k]);
        let t = if b.s > a.s { ((s - a.s) / (b.s - a.s)).clamp(0.0, 1.0) } else { 0.0 };
        g.datums[k - 1] + t * (g.datums[k] - g.datums[k - 1])
    };
    if (s1 - s0).abs() < 1e-3 {
        return 0.0;
    }
    ((datum(s1) - datum(s0)) / (s1 - s0)).abs()
}

/// One junction pad's measures (`measure`).
struct JRes {
    node: usize,
    /// stacked paving (m2), holes (m2), carriageway steps (m)
    stack_m2: f64,
    hole_m2: f64,
    step_m: f64,
    /// roll: the steepest local slope, its limit, the cells over it (world 1 m lattice)
    slope_max: f64,
    limit: f64,
    over: Vec<(i64, i64)>,
    /// lean: the plane's fall across the main approach, and the points it was fitted to (m2)
    lean: f64,
    fit_m2: f64,
}

/// The least-squares plane through a pad's carriageway heights (`top`, a 1 m
/// grid `nx + 1` wide) at the points `fit` keeps: its plan gradient (dy/dx,
/// dy/dz) and the number of points; None under 3 points or on a line.
fn plane_fit(top: &[f64], fit: &[bool], nx: usize) -> Option<([f64; 2], usize)> {
    let w = nx + 1;
    let pts: Vec<[f64; 3]> = top.iter().enumerate().filter(|(k, _)| fit[*k]).map(|(k, &y)| [(k % w) as f64, (k / w) as f64, y]).collect();
    if pts.len() < 3 {
        return None;
    }
    let n = pts.len() as f64;
    let (mx, mz, my) = pts.iter().fold((0.0, 0.0, 0.0), |a, p| (a.0 + p[0] / n, a.1 + p[1] / n, a.2 + p[2] / n));
    let (mut sxx, mut sxz, mut szz, mut sxy, mut szy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for p in &pts {
        let (x, z, y) = (p[0] - mx, p[1] - mz, p[2] - my);
        sxx += x * x;
        sxz += x * z;
        szz += z * z;
        sxy += x * y;
        szy += z * y;
    }
    let det = sxx * szz - sxz * sxz;
    if det.abs() < 1e-9 {
        return None;
    }
    Some(([(sxy * szz - szy * sxz) / det, (szy * sxx - sxy * sxz) / det], pts.len()))
}

/// Monotone chain convex hull (x, z).
fn convex_hull(mut p: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    p.sort_by(|a, b| a.partial_cmp(b).unwrap());
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<[f64; 2]> = vec![];
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &[f64; 2]>> = if pass == 0 { Box::new(p.iter()) } else { Box::new(p.iter().rev()) };
        for &q in it {
            while h.len() >= start + 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    h
}

fn in_hull(h: &[[f64; 2]], x: f64, z: f64) -> bool {
    (0..h.len()).all(|i| {
        let (a, b) = (h[i], h[(i + 1) % h.len()]);
        (b[0] - a[0]) * (z - a[1]) - (b[1] - a[1]) * (x - a[0]) >= 0.0
    })
}

/// Even-odd point in polygon (x, z).
fn in_ring(r: &[[f64; 2]], x: f64, z: f64) -> bool {
    let mut inside = false;
    let mut j = r.len() - 1;
    for i in 0..r.len() {
        let (a, b) = (r[i], r[j]);
        if (a[1] > z) != (b[1] > z) && x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}
