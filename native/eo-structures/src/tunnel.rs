//! Stage A7: tunnel bores and portals (built only with `--tunnels`).
//!
//! A built tunnel chain is swept like a deck (`sweep.rs`, `Draw::Tunnel`: the
//! profile from A1 is its roadway), and each of its stations is either
//! covered (the drawn ground over the whole section stands over the bore's
//! roof) or open. Covered stretches are the bore: the roadway with its
//! lane paint, a raised walkway behind a kerb each side, walls up to the
//! spring line and a vault over the crown, lined in cream tile, a linear
//! luminaire along the crown, lights along it (`StructureWorld::tunnel_lights`).
//! Open stretches (the approach cut between the street and the portal, and
//! whole underpasses the ground never covers) are the roadway and walkways
//! between retaining walls that stand a parapet over the ground beside them
//! and reach under it. Where the two meet a portal headwall closes the
//! hillside over the bore's mouth. The ground the open stretches cut through
//! is handed to the terrain and the collision heightfield as cut polygons
//! (`StructureWorld::terrain_cuts`).
//!
//! Collision (`mesh::collide`): the roadway walks (street), the walkways,
//! walls, vault and headwalls block (barrier); the luminaire does not.
//!
//! The sizes below are structure-only (no street standard), INFERRED as
//! marked; the walkway kerb is the street's own kerb face height
//! (`StreetOptions::curb_face_height`, from `curb-height-sf-standard`).

#[path = "island_lighting.rs"]
mod island_lighting;
use crate::IslandTunnelSection;

#[path = "presidio_lining.rs"]
mod presidio;
#[path = "stockton_lighting.rs"]
mod stockton_lighting;

use crate::mesh::{self, Builder, P, V3, p};
use crate::section::Dims;
use crate::sweep::{Station, Sweep};
use crate::{BORE_CLEAR_M, Chain, StructureClass};

/// The raised walkway behind the kerb each side of a bore. INFERRED: the
/// Broadway Tunnel's narrow walkway behind a low curb (reference sheet
/// 5.10, first-hand photo notes; its width is not sourced, section 1.7).
pub(crate) const WALKWAY_M: f64 = 0.9;
/// Height of the bore's walls from the walkway to the vault's spring line.
/// INFERRED, structure-only.
pub(crate) const SPRING_M: f64 = 4.0;
/// Thickness of the lining and roof over the crown (what the cover test adds
/// to the clear height). INFERRED, structure-only.
pub(crate) const ROOF_M: f64 = 0.6;
/// Concrete roof-slab thickness above the flat ceiling soffit of a shallow
/// bridge-underpass box (keeps headwall and canopy top flush beneath the
/// overhead bridge deck slab without intruding through its asphalt). INFERRED.
pub(crate) const BRIDGE_ROOF_M: f64 = 0.20;
/// Portal and retaining wall thickness. INFERRED, structure-only (the plan's
/// listed "portal wall thickness").
pub(crate) const WALL_M: f64 = 0.6;
/// How far a portal headwall reaches past the bore's walls either side.
/// INFERRED, structure-only.
pub(crate) const WING_M: f64 = 3.0;
/// Retaining walls and headwalls stand this far over the ground beside
/// them (a parapet). INFERRED, structure-only.
pub(crate) const PARAPET_M: f64 = 0.45;
/// Walls reach this far under the ground they stand in. INFERRED, a drawing
/// depth.
pub(crate) const EMBED_M: f64 = 1.0;
/// Lights along the crown of a bore, this far apart. INFERRED: the real
/// Broadway Tunnel has one continuous linear luminaire along the crown
/// (sheet 5.10); point lights at this pitch stand for it.
pub(crate) const LIGHT_PITCH_M: f64 = 8.0;
/// A light hangs this far under the crown (the luminaire's face).
pub(crate) const LIGHT_DROP_M: f64 = 0.15;
/// A covered or open stretch shorter than this joins its neighbours (a
/// tolerance on the terrain's 10 m cells).
pub(crate) const STRETCH_MIN_M: f64 = 12.0;
/// A mapped bore without bare-earth cover can pass under a plaza or a building.
/// Close the deep part of that cut with a roof. INFERRED (a drawing rule).
pub(crate) const OPEN_DEEP_M: f64 = 2.0;
/// The cut's floor lies this far under the roadway (the ground the open
/// stretches cut through is lowered to it). A drawing depth.
pub(crate) const CUT_BELOW_M: f64 = 1.0;
/// A bore that meets the street (a paved end) opens this far in from its
/// end at least, so its portal stands clear of the street: the drawn
/// ground slopes from the street held under it to the hillside over one
/// whole terrain cell (8 m x the ground-plan scale), which would otherwise
/// lie across the mouth. INFERRED (a drawing reach, over one 10 m cell).
pub(crate) const PORTAL_OPEN_M: f64 = 12.0;

/// A portal's arch (stage A9): a band this wide round each bore's opening,
/// standing this far proud of the headwall's face (a cast arch ring, as the
/// city's 1914-1952 portals have). INFERRED, structure-only (no portal
/// drawing is sourced; reference sheet 1.7).
pub(crate) const ARCH_W_M: f64 = 0.8;
pub(crate) const ARCH_PROUD_M: f64 = 0.3;

/// The bore's lining tint (sRGB): glossy small cream-yellow tiles over the
/// whole wall and vault (reference sheet 5.10, Broadway Tunnel interior,
/// first-hand photo notes; no measured reflectance is sourced). INFERRED.
pub(crate) const TILE_TINT: [u8; 3] = [222, 208, 168];
/// Identifies the same tile material with discrete wall lights.
pub(crate) const WALL_TILE_TINT: [u8; 3] = [222, 208, 167];
/// The luminaire strip (sRGB): a light grey housing.
pub(crate) const LUMINAIRE_RGB: [u8; 3] = [200, 200, 196];

/// The tunnel's own part of a sweep.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TunnelInfo {
    /// Per sweep station: covered (the bore) or open (a cut).
    pub covered: Vec<bool>,
    /// Per sweep station: the drawn ground just outside each wall (+n, -n).
    pub beside: Vec<[f64; 2]>,
    /// Per sweep station and side (+n, -n): the offset of the wall's inside
    /// face and of its back (positive, outward from the centreline). A side
    /// that meets a twin bore close by (`twin`) stops at the middle between
    /// the two (a centre wall each half of, no walkway or wing past it).
    pub wall: Vec<[f64; 2]>,
    pub back: Vec<[f64; 2]>,
    pub twin: Vec<[bool; 2]>,
    /// The walkway kerb's height (`StreetOptions::curb_face_height`).
    pub kerb: f64,
    pub island_section: Option<crate::IslandTunnelSection>,
    pub plaza_soffit: Option<f64>,
    /// True at `[start, end]` when this tunnel meets a bridge deck directly at
    /// a shared portal threshold (no ground approach cut between them).
    pub bridge_handoff: [bool; 2],
    /// At the upper island approaches the slab and the back of both
    /// retaining walls end at the same bearing above the lower carriageway.
    pub upper_soffits: Option<Vec<f64>>,
}

impl TunnelInfo {
    pub(crate) fn crown_y(&self, floor: f64) -> f64 {
        self.plaza_soffit
            .unwrap_or_else(|| floor + self.island_section.map_or(BORE_CLEAR_M, |s| s.crown()))
    }

    /// Minimum clear vertical headroom (metres) across the driven carriageway
    /// `[-half, +half]` at station `i`, accounting for the actual crowned or
    /// banked carriageway floor, vault arch, flat soffit, and crown luminaire drop.
    pub(crate) fn min_headroom_m(&self, sw: &Sweep, st: &Station, i: usize, box_section: bool) -> f64 {
        self.vehicle_headroom_m(sw, st, i, box_section, 0.0).0
    }

    /// Worst-case clear headroom `(min_headroom_m, worst_u)` for a vehicle of
    /// width `vehicle_width_m` positioned anywhere laterally across the driven
    /// carriageway `[-st.half, +st.half]`, checking both roof corners and any
    /// crown luminaire drop above the actual crowned/banked road floor.
    pub(crate) fn vehicle_headroom_m(
        &self,
        sw: &Sweep,
        st: &Station,
        i: usize,
        box_section: bool,
        vehicle_width_m: f64,
    ) -> (f64, f64) {
        let crown = self.crown_y(st.y);
        let flat = box_section
            || self.plaza_soffit.is_some()
            || matches!(self.island_section, Some(crate::IslandTunnelSection::Flat { .. }));
        let (uc, a) = crown_of(self.wall[i]);
        let a = a.max(1e-6);
        let spring = st.y + self.island_section.map_or(SPRING_M, |s| s.height(1.0));
        let ceiling_at = |u: f64| -> f64 {
            let base = if flat {
                crown
            } else {
                let ratio = ((u - uc) / a).clamp(-1.0, 1.0);
                match self.island_section {
                    Some(section) => st.y + section.height(ratio),
                    None => spring + (crown - spring) * (1.0 - ratio * ratio).max(0.0).sqrt(),
                }
            };
            let drop = if flat || (u - uc).abs() <= 0.25 { LIGHT_DROP_M } else { 0.0 };
            base - drop
        };

        let half_v = (0.5 * vehicle_width_m).clamp(0.0, st.half);
        let span = (st.half - half_v).max(0.0);
        let steps = 8usize;
        let mut worst = f64::INFINITY;
        let mut worst_u = 0.0;
        for k in 0..=steps {
            let center = -span + 2.0 * span * (k as f64 / steps as f64);
            for u in [center - half_v, center, center + half_v] {
                let floor = road(sw, st, u);
                let h = (ceiling_at(u) - floor).max(0.0);
                if h < worst {
                    worst = h;
                    worst_u = u;
                }
            }
        }
        (if worst.is_finite() { worst } else { 0.0 }, worst_u)
    }
}

/// Half the bore's inside width (roadway and walkways) at a station, with
/// no twin beside it.
pub(crate) fn inner(st: &Station) -> f64 {
    st.half + WALKWAY_M
}

/// Two tunnel chains this close to parallel (degrees) share their middle.
const TWIN_ALONG_DEG: f64 = 30.0;

/// What the tunnel's stations are: covered where the drawn ground over the
/// section (centre and both wall backs) stands over the roof, open
/// elsewhere; short stretches join their neighbours; the ends at a street
/// open; each side's walls, stopping halfway to a twin bore (`twins`: the
/// other drawn tunnel chains) running alongside closer than the two bores'
/// widths.
/// Roof slab thickness above `crown_y`: `BRIDGE_ROOF_M` for shallow bridge-underpass
/// box sections so the headwall/canopy stays flush beneath the overhead bridge deck,
/// `ROOF_M` elsewhere (including the authored Golden Gate Toll Plaza lid).
fn roof_thick(c: &Chain, info: &TunnelInfo) -> f64 {
    if crate::underpass_bridge_fix_enabled()
        && info.plaza_soffit.is_some()
        && !c.pieces.iter().any(|p| p.way == "1525327158")
    {
        BRIDGE_ROOF_M
    } else {
        ROOF_M
    }
}

/// Covered stretch arc length and whether both ends of the covered stretch
/// open to portals (used to clamp portal canopy extrusion so it never shoots
/// past the far portal or overlaps the opposing portal's canopy).
fn covered_stretch_bounds(sw: &Sweep, info: &TunnelInfo, k: usize) -> (f64, bool) {
    let n = sw.st.len();
    let mut lo = k;
    while lo > 0 && info.covered[lo - 1] {
        lo -= 1;
    }
    let mut hi = k;
    while hi + 1 < n && info.covered[hi + 1] {
        hi += 1;
    }
    let len = (sw.st[hi].s - sw.st[lo].s).max(0.0);
    let left_portal = lo > 0 || info.bridge_handoff[0];
    let right_portal = hi + 1 < n || info.bridge_handoff[1];
    (len, left_portal && right_portal)
}

/// True when side `k` at station `i` faces a parallel twin bore at the same level
/// (a center median divider), as opposed to a higher parallel surface frontage road
/// whose `twin[i][k]` flag only suppresses overhanging portal wings.
fn is_median_twin(info: &TunnelInfo, st: &Station, i: usize, k: usize) -> bool {
    info.twin[i][k]
        && (info.back[i][k] - info.wall[i][k] > WALL_M + 0.05 || info.beside[i][k] <= st.y + 0.6)
}

pub(crate) fn info(
    st: &[Station],
    streets: &eo_street::StreetWorld,
    kerb: f64,
    paved: [bool; 2],
    bridge_handoff: [bool; 2],
    twins: &[&Chain],
    decks: &[&Chain],
    island: Option<(crate::island_section::Dimensions, crate::IslandTunnelSection)>,
    mut plaza_soffit: Option<f64>,
) -> TunnelInfo {
    let fix_on = crate::underpass_bridge_fix_enabled();
    let explicit_plaza = plaza_soffit.is_some();
    let island_section = island.map(|(_, shape)| shape);
    let upper_soffits = island.and_then(|(dims, shape)| dims.upper_soffits(shape, st, twins));
    let crown = island_section.map_or(BORE_CLEAR_M, |section| section.crown());
    let ground = |x, z| streets.carpet_y(x, z);
    let cos = TWIN_ALONG_DEG.to_radians().cos();
    let mut wall = vec![];
    let mut back = vec![];
    let mut twin = vec![];
    let mut upper_frontage: Vec<[Option<(f64, f64)>; 2]> = Vec::with_capacity(st.len());
    for s in st {
        let nominal = inner(s);
        let (mut w, mut bk, mut tw) = ([nominal; 2], [nominal + WALL_M; 2], [false; 2]);
        for d in twins {
            let (sd, dist) = d.project(s.x, s.z);
            let f = d.frame(sd);
            if fix_on {
                let along = (s.x - f.x) * f.tx + (s.z - f.z) * f.tz;
                if (sd <= 1e-6 && along < -1.0) || (sd >= d.length() - 1e-6 && along > 1.0) {
                    continue;
                }
            } else if sd <= 0.0 || sd >= d.length() {
                continue;
            }
            let d_nom = d.half_at(sd) + WALKWAY_M;
            let reach = d_nom + WALL_M + nominal + WALL_M;
            let wing_reach = d_nom + WING_M + nominal + WING_M;
            if (d.y_at(sd) - s.y).abs() >= SPRING_M || (f.tx * s.tx + f.tz * s.tz).abs() < cos {
                continue;
            }
            let k = if (f.x - s.x) * s.nx + (f.z - s.z) * s.nz >= 0.0 { 0 } else { 1 };
            let mid = dist / 2.0;
            if dist < reach {
                if mid < bk[k] {
                    bk[k] = mid.max(s.half + 0.05);
                    w[k] = (mid - WALL_M / 2.0).clamp(s.half, nominal);
                    tw[k] = true;
                }
            } else if fix_on && dist <= 16.0 && dist < wing_reach {
                // Parallel twin bores within <= 16 m spacing (e.g. a divided underpass
                // separated by a center median): keep each bore's own inner walkway and
                // wall face, extend `back` cleanly to the median centerline, and suppress
                // colliding `+WING_M` wings so both bores unite cleanly across the median.
                let target_bk = mid.max(nominal + WALL_M);
                if !tw[k] || target_bk < bk[k] {
                    bk[k] = target_bk;
                    tw[k] = true;
                }
            }
        }
        let mut uf = [None; 2];
        if fix_on {
            for (k, sgn) in [(0usize, 1.0f64), (1, -1.0)] {
                if tw[k] {
                    continue;
                }
                if let Some((edge_dist, upper_y)) = streets.higher_parallel_carriageway(
                    s.x,
                    s.z,
                    s.y,
                    s.tx,
                    s.tz,
                    s.ox * sgn,
                    s.oz * sgn,
                    (nominal + WING_M + 5.0).max(14.5),
                    0.85,
                    None,
                ) {
                    uf[k] = Some((edge_dist, upper_y));
                    if edge_dist < nominal + WING_M {
                        bk[k] = bk[k].min(edge_dist).max(s.half + 0.45);
                        w[k] = w[k].min((bk[k] - WALL_M).max(s.half + 0.15));
                        tw[k] = true;
                    }
                }
            }
        }
        upper_frontage.push(uf);
        wall.push(w);
        back.push(bk);
        twin.push(tw);
    }
    let mut covered: Vec<bool> = st
        .iter()
        .zip(&back)
        .map(|(s, bk)| {
            let g = [bk[0], 0.0, -bk[1]].iter().map(|&u| ground(s.x + s.ox * u, s.z + s.oz * u)).fold(f64::INFINITY, f64::min);
            g >= s.y + crown + ROOF_M
        })
        .collect();
    let bare_earth_covered = covered.iter().any(|&c| c);
    // General bridge-underpass box regime: when a tunnel has shallow bare-earth cover
    // and is spanned overhead by a built `ChainKind::Deck`, cover the actual bridge +
    // flanking sidewalk footprint as a flat architectural-concrete box whose ceiling
    // stays strictly beneath the overhead bridge deck while preserving bus/truck headroom.
    let mut bridge_underpass = false;
    if fix_on && !bare_earth_covered && !explicit_plaza && island_section.is_none() && st.len() >= 3 {
        let mut under_deck = vec![false; st.len()];
        // (directly under a deck, not just under its walk's pad)
        let mut core = vec![false; st.len()];
        let mut min_deck_y = f64::INFINITY;
        let mut min_soffit_y = f64::INFINITY;
        for d in decks {
            let bridge_walk = d
                .pieces
                .first()
                .and_then(|p| streets.city.segments.get(p.segment))
                .map(|seg| {
                    let wl = seg.sidewalk_left.or(seg.sidewalk_w).unwrap_or(0.0).max(0.0);
                    let wr = seg.sidewalk_right.or(seg.sidewalk_w).unwrap_or(0.0).max(0.0);
                    wl.max(wr)
                })
                .unwrap_or(0.0);
            let cover_pad = bridge_walk.max(2.0) + 1.5;
            let deck_len = d.length();
            for i in 1..st.len() - 1 {
                let s = &st[i];
                let (sd, dist) = d.project(s.x, s.z);
                let df = d.frame(sd);
                let along = (s.x - df.x) * df.tx + (s.z - df.z) * df.tz;
                if (sd <= 1e-6 && along < -3.0) || (sd >= deck_len - 1e-6 && along > 3.0) {
                    continue;
                }
                let dh = d.half_at(sd);
                let dy = d.y_at(sd);
                let (covered_here, deck_core_here) = if crate::fillmore_bridge::active() && crate::fillmore_bridge::is_fillmore_bridge(d) {
                    let scale = eo_data::groundscale::scale();
                    let signed_u = (s.x - df.x) * df.nx + (s.z - df.z) * df.nz;
                    (
                        signed_u >= crate::fillmore_bridge::WEST_FASCIA_X * scale
                            && signed_u <= crate::fillmore_bridge::EAST_FASCIA_X * scale,
                        signed_u >= (crate::fillmore_bridge::WEST_CURB_X - 1.5) * scale
                            && signed_u <= (crate::fillmore_bridge::EAST_CURB_X + 1.5) * scale,
                    )
                } else {
                    (dist <= dh + cover_pad, dist <= dh + bridge_walk.max(1.5))
                };
                if covered_here && dy > s.y + 2.5 {
                    under_deck[i] = true;
                    if deck_core_here {
                        core[i] = true;
                        min_deck_y = min_deck_y.min(dy);
                        min_soffit_y = min_soffit_y.min(dy - d.depth_at(sd));
                    }
                }
            }
        }
        // The flat ceiling is held by the deck. Where the road climbs out past the deck's edge and a truck
        // would no longer fit under it, the box ends and the road is open.
        let truck_floor = min_deck_y - BRIDGE_ROOF_M - 0.28 - (3.66 + LIGHT_DROP_M + 0.04);
        for (i, s) in st.iter().enumerate() {
            if under_deck[i] && !core[i] && s.y + streets.o.cross_slope * s.half > truck_floor {
                under_deck[i] = false;
            }
        }
        if under_deck.windows(2).any(|w| w[0] && w[1]) && min_deck_y.is_finite() {
            covered = under_deck;
            let max_road_y = st
                .iter()
                .zip(&covered)
                .filter(|&(_, &cov)| cov)
                .map(|(s, _)| s.y + streets.o.cross_slope * s.half)
                .fold(f64::NEG_INFINITY, f64::max);
            // Leave 0.28 m clearance below the bridge deck centerline so cross-sloped urban
            // bridges (e.g. Fillmore Bridge W>E slope + 15 cm bus-lane gutter drop) never have
            // the flat underpass box roof poke up through their lower-side curb or gutter.
            let max_allowed = min_deck_y - BRIDGE_ROOF_M - 0.28;
            let min_vehicle_ceiling = max_road_y + 3.66 + LIGHT_DROP_M + 0.04;
            let box_ceiling = min_soffit_y.max(min_vehicle_ceiling).min(max_allowed);
            if box_ceiling > max_road_y + 2.5 {
                plaza_soffit = Some(box_ceiling);
                bridge_underpass = true;
            }
        }
    }
    if !bridge_underpass {
        // runs shorter than STRETCH_MIN_M flip (covered gaps first, then open ones).
        for want in [false, true] {
            let n = covered.len();
            let mut i = 0;
            while i < n {
                let mut j = i;
                while j + 1 < n && covered[j + 1] == covered[i] {
                    j += 1;
                }
                let len = st[j].s - st[i].s;
                let inside = i > 0 && j + 1 < n;
                if covered[i] == want && inside && len < STRETCH_MIN_M {
                    for c in covered.iter_mut().take(j + 1).skip(i) {
                        *c = !want;
                    }
                }
                i = j + 1;
            }
        }
        // the mouths at the street open at least PORTAL_OPEN_M.
        if let (Some(first), Some(last)) = (st.first().map(|s| s.s), st.last().map(|s| s.s)) {
            for (c, s) in covered.iter_mut().zip(st) {
                if (paved[0] && s.s - first < PORTAL_OPEN_M) || (paved[1] && last - s.s < PORTAL_OPEN_M) {
                    *c = false;
                }
            }
        }
    }
    let mut beside: Vec<[f64; 2]> = st
        .iter()
        .zip(&back)
        .map(|(s, bk)| {
            let (p, n) = (bk[0] + 0.5, bk[1] + 0.5);
            [ground(s.x + s.ox * p, s.z + s.oz * p), ground(s.x - s.ox * n, s.z - s.oz * n)]
        })
        .collect();
    if fix_on {
        // Clamp open-cut retaining walls beside a higher surface frontage road so their
        // top and coping tuck cleanly flush beneath the frontage edge instead of poking
        // `PARAPET_M + COPING_H_M` up through the frontage asphalt.
        for i in 0..st.len() {
            for k in 0..2 {
                if let Some((edge_dist, upper_y)) = upper_frontage[i][k] {
                    let flush_beside = upper_y - PARAPET_M - crate::walls::COPING_H_M - 0.02;
                    if edge_dist <= back[i][k] + 6.0 {
                        beside[i][k] = flush_beside;
                    } else {
                        beside[i][k] = beside[i][k].min(flush_beside);
                    }
                }
            }
        }
    }
    if !bridge_underpass && !covered.iter().any(|&c| c) {
        // Bare-earth elevation excludes buildings and elevated plazas. Reconstruct
        // cover over deep stations, leaving the street mouths open.
        for (i, s) in st.iter().enumerate() {
            let at_mouth = (paved[0] && s.s - st[0].s < PORTAL_OPEN_M)
                || (paved[1] && st.last().unwrap().s - s.s < PORTAL_OPEN_M);
            covered[i] = !at_mouth && beside[i][0].max(beside[i][1]) - s.y > OPEN_DEEP_M;
        }
    }
    // Bare earth can be open sky while an elevated surface road spans
    // the bore. A short underpass has room for a roof between its ends
    // even when both normal approach-cut setbacks overlap.
    if !bridge_underpass && !covered.windows(2).any(|pair| pair[0] && pair[1]) {
        for i in 1..st.len().saturating_sub(1) {
            let s = &st[i];
            let roof = s.y + crown + ROOF_M;
            let overhead = [-s.half, 0.0, s.half].iter().all(|&u| {
                let p = s.at(u, roof);
                streets.carriageway_near(p[0], p[2], roof).is_some_and(|h| h >= roof)
            });
            covered[i] |= overhead;
        }
    }
    if explicit_plaza && covered.len() >= 3 {
        let last = covered.len() - 1;
        for (i, k) in covered.iter_mut().enumerate() {
            *k = i > 0 && i < last;
        }
    }
    // For a direct Bridge <-> Tunnel portal handoff, keep the bore continuously
    // covered right up to the threshold station (filling any shallow cover gap
    // within `PORTAL_OPEN_M` of the threshold) so the portal headwall meets the
    // bridge deck directly with zero open-cut gap between deck and bore.
    if bridge_handoff[0] && covered.len() >= 2 {
        if let Some(first_cov) = covered.iter().position(|&c| c) {
            if st[first_cov].s - st[0].s <= PORTAL_OPEN_M + 1e-6 {
                for c in &mut covered[..=first_cov] {
                    *c = true;
                }
            } else {
                covered[0] = true;
            }
        }
    }
    if bridge_handoff[1] && covered.len() >= 2 {
        if let Some(last_cov) = covered.iter().rposition(|&c| c) {
            let last_s = st.last().unwrap().s;
            if last_s - st[last_cov].s <= PORTAL_OPEN_M + 1e-6 {
                for c in &mut covered[last_cov..] {
                    *c = true;
                }
            } else if let Some(last) = covered.last_mut() {
                *last = true;
            }
        }
    }
    TunnelInfo { covered, beside, wall, back, twin, kerb, island_section, plaza_soffit, bridge_handoff, upper_soffits }
}

/// True when a tunnel chain uses a rectangular box lining section.
pub(crate) fn is_box_section(c: &Chain) -> bool {
    presidio::applies(c)
}

/// The road's height at offset `u` of a station (the deck top's points).
fn road(sw: &Sweep, st: &Station, u: f64) -> f64 {
    sw.top(st, u.clamp(-st.half, st.half))
}

/// The bore's crown offset (the middle between its walls) and half span.
pub(crate) fn crown_of(w: [f64; 2]) -> (f64, f64) {
    ((w[0] - w[1]) / 2.0, (w[0] + w[1]) / 2.0)
}

pub(crate) fn bore_outline_pub(sw: &Sweep, st: &Station, info: &TunnelInfo, i: usize, lod: u8, box_section: bool) -> Vec<P> {
    bore_outline(sw, st, info, i, lod, box_section)
}

pub(crate) fn station_index_pub(sw: &Sweep, st: &Station) -> usize {
    station_index(sw, st)
}

/// The bore's inside outline at a station (sweep index `i`), from the +n
/// walkway's back up the +n wall, over the vault, down the -n wall to the
/// -n walkway's back (so the faces it sweeps look into the bore).
fn bore_outline(sw: &Sweep, st: &Station, info: &TunnelInfo, i: usize, lod: u8, box_section: bool) -> Vec<P> {
    let w = info.wall[i];
    let (wy_p, wy_n) = (road(sw, st, st.half) + info.kerb, road(sw, st, -st.half) + info.kerb);
    let spring = st.y + info.island_section.map_or(SPRING_M, |section| section.height(1.0));
    let crown = info.crown_y(st.y);
    if box_section || info.plaza_soffit.is_some() || matches!(info.island_section, Some(crate::IslandTunnelSection::Flat { .. })) {
        return vec![p(w[0], wy_p, 0.3), p(w[0], crown, 0.15), p(-w[1], crown, 0.15), p(-w[1], wy_n, 0.3)];
    }
    let (uc, a) = crown_of(w);
    let segs = match (info.island_section.is_some(), lod) {
        (true, 0) => 12,
        (true, 1) => 10,
        (true, _) => 8,
        (false, 0) => 10,
        (false, 1) => 4,
        (false, _) => 2,
    };
    let mut out = vec![p(w[0], wy_p, 0.3), p(w[0], spring, 0.2)];
    for k in 1..segs {
        let t = std::f64::consts::PI * k as f64 / segs as f64;
        let y = info.island_section.map_or(spring + (crown - spring) * t.sin(), |section| st.y + section.height(t.cos()));
        out.push(p(uc + a * t.cos(), y, 0.15));
    }
    out.push(p(-w[1], spring, 0.2));
    out.push(p(-w[1], wy_n, 0.3));
    out
}

/// The walkway each side: the kerb face and the walkway top, ordered so the
/// faces look into the bore and up.
fn walkway(sw: &Sweep, st: &Station, info: &TunnelInfo, i: usize, side: f64) -> Vec<P> {
    let h = st.half;
    let y = road(sw, st, side * h);
    let k = info.kerb;
    if side > 0.0 {
        vec![p(h, y, 0.4), p(h, y + k, 0.3), p(info.wall[i][0], y + k, 0.3)]
    } else {
        vec![p(-info.wall[i][1], y + k, 0.3), p(-h, y + k, 0.3), p(-h, y, 0.4)]
    }
}

/// A retaining wall of the open cut on one side, as a prism outline: its
/// inside face from the walkway up to a parapet over the ground beside it,
/// its top, its back down under that ground.
fn cut_wall(sw: &Sweep, st: &Station, info: &TunnelInfo, i: usize, side: f64) -> Vec<P> {
    let k = if side > 0.0 { 0 } else { 1 };
    let (w, bk) = (info.wall[i][k], info.back[i][k]);
    let beside = info.beside[i][k];
    let wy = road(sw, st, side * st.half) + info.kerb;
    let mut top = beside.max(wy) + PARAPET_M;
    if let Some(shape @ crate::IslandTunnelSection::Flat { .. }) = info.island_section {
        // The outer hillside is retained by the upper level. Extending a
        // lower wall up to that hillside cuts through a westbound lane.
        top = top.min(shape.lining_top(st.y));
    }
    // (down past the cut's floor, where the ground behind it is lowered to.)
    let mut base = beside.min(wy).min(st.y - CUT_BELOW_M) - EMBED_M;
    if let Some(soffits) = &info.upper_soffits {
        base = base.max(soffits[i]);
    }
    if side > 0.0 {
        vec![p(w, wy, 0.4), p(w, top, 0.3), p(bk, top, 0.3), p(bk, base, 0.5)]
    } else {
        vec![p(-bk, base, 0.5), p(-bk, top, 0.3), p(-w, top, 0.3), p(-w, wy, 0.4)]
    }
}

/// A cut wall's coping (stage A9): a cap `walls::COPING_H_M` deep over its
/// top, `walls::COPING_OUT_M` proud of each face, as a prism outline.
fn coping(sw: &Sweep, st: &Station, info: &TunnelInfo, i: usize, side: f64) -> Vec<P> {
    let k = if side > 0.0 { 0 } else { 1 };
    let (w, bk) = (info.wall[i][k], info.back[i][k]);
    let wy = road(sw, st, side * st.half) + info.kerb;
    let top = info.beside[i][k].max(wy) + PARAPET_M;
    let (c, h) = (crate::walls::COPING_OUT_M, crate::walls::COPING_H_M);
    let out_c = if crate::underpass_bridge_fix_enabled() && info.twin[i][k] { 0.0 } else { c };
    if side > 0.0 {
        vec![p(w - c, top - 0.02, 0.4), p(w - c, top + h, 0.35), p(bk + out_c, top + h, 0.35), p(bk + out_c, top - 0.02, 0.4)]
    } else {
        vec![p(-bk - out_c, top - 0.02, 0.4), p(-bk - out_c, top + h, 0.35), p(-w + c, top + h, 0.35), p(-w + c, top - 0.02, 0.4)]
    }
}

/// The luminaire under the crown: a small box, its faces looking out.
fn luminaire(st: &Station, info: &TunnelInfo, i: usize) -> Vec<P> {
    let crown = info.crown_y(st.y);
    let (uc, _) = crown_of(info.wall[i]);
    let (hw, d) = (0.15, 0.12);
    vec![p(uc + hw, crown - 0.02, 0.0), p(uc + hw, crown - d, 0.0), p(uc - hw, crown - d, 0.0), p(uc - hw, crown - 0.02, 0.0)]
}

fn ceiling_fixture(b: &mut Builder, st: &Station, centre: V3, u: f64, half_length: f64) {
    fixture(b, st, centre, u, half_length, false);
}

fn fixture(b: &mut Builder, st: &Station, centre: V3, u: f64, half_length: f64, on_wall: bool) {
    let ring = |drop: f64| [(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)].map(|(end, side)| {
        let along = end * half_length;
        let across = side * LIGHT_DROP_M;
        [centre[0] + along * st.tx + across * st.nx, centre[1] + along * st.slope - drop, centre[2] + along * st.tz + across * st.nz]
    });
    let top = ring(0.0);
    let lens = ring(LIGHT_DROP_M);
    let face = |b: &mut Builder, points: [V3; 4], normal: V3, tint| {
        let verts = points.map(|point| b.v(point, normal, tint, 0.0, [st.s, u], StructureClass::Metal));
        b.quad(verts, normal);
    };
    if on_wall {
        // A wall bracket exposes its top. Omit the back flush against the tile.
        face(b, top, mesh::normal3(st, [0.0, 1.0]), [64, 64, 62]);
    }
    for (k, normal) in [[-st.tx, 0.0, -st.tz], [st.nx, 0.0, st.nz], [st.tx, 0.0, st.tz], [-st.nx, 0.0, -st.nz]].into_iter().enumerate() {
        if on_wall && k == (if u > 0. { 1 } else { 3 }) { continue; }
        let j = (k + 1) % 4;
        face(b, [top[k], top[j], lens[j], lens[k]], normal, [64, 64, 62]);
    }
    face(b, lens, mesh::normal3(st, [0.0, -1.0]), LUMINAIRE_RGB);
}

/// Runs of consecutive positions of `idx` whose stations are all `want`
/// (covered or open), as position ranges (each at least one step).
fn stretches(info: &TunnelInfo, idx: &[usize], want: bool) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut q = 0;
    while q + 1 < idx.len() {
        // a step belongs to the covered bore when both its stations are.
        let step = |q: usize| (info.covered[idx[q]] && info.covered[idx[q + 1]]) == want;
        if !step(q) {
            q += 1;
            continue;
        }
        let a = q;
        while q + 1 < idx.len() && step(q) {
            q += 1;
        }
        out.push((a, q));
    }
    out
}

/// One stretch of a tunnel chain at one level (`tiles.rs`, as `mesh::run`
/// for a deck): roadway, paint, walkways; the bore over covered steps, the
/// cut's walls over open ones; a portal headwall where a covered step meets
/// an open one.
/// Returns the index range of the lining and walkways, whose openings
/// follow the tunnel topology. Portal headwalls can span several levels.
pub(crate) fn run(b: &mut Builder, sw: &Sweep, c: &Chain, idx: &[usize], lod: u8, dims: &Dims) -> std::ops::Range<usize> {
    let Some(info) = sw.tunnel.as_ref() else { return 0..0 };
    let gutter = sw.cross[1];
    let bw = dims.barrier_base;
    // the roadway, one strip per piece's tint.
    let mut start = 0;
    while start + 1 < idx.len() {
        let pi = mesh::piece_index(c, (sw.st[idx[start]].s + sw.st[idx[start + 1]].s) / 2.0);
        let mut end = start + 1;
        while end + 1 < idx.len() && mesh::piece_index(c, (sw.st[idx[end]].s + sw.st[idx[end + 1]].s) / 2.0) == pi {
            end += 1;
        }
        mesh::strip(b, sw, &idx[start..=end], StructureClass::DeckSurface, sw.asphalt[pi], &|st| mesh::deck_top(sw, st, lod, gutter, bw));
        start = end;
    }
    if lod < 2 {
        mesh::paint(b, sw, c, idx, dims, lod);
    }
    let lining_start = b.m.indices.len();
    let at = |st: &Station| station_index(sw, st);
    let fix_on = crate::underpass_bridge_fix_enabled();
    let bridge_underpass = fix_on
        && info.plaza_soffit.is_some()
        && !c.pieces.iter().any(|p| p.way == "1525327158");
    for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
        if bridge_underpass && idx.iter().any(|&si| is_median_twin(info, &sw.st[si], si, k)) {
            // Keep the raised median-side tunnel walkway strictly inside the covered bore
            // (capped cleanly at portal faces) so no floating concrete shelf protrudes in
            // front of the center pier along open approaches.
            for (a, z) in stretches(info, idx, true) {
                let part = &idx[a..=z];
                mesh::strip(b, sw, part, StructureClass::Concrete, sw.tint, &|st| walkway(sw, st, info, at(st), side));
                let last_st = sw.st.len() - 1;
                for &(si, open_neighbor, sgn_t) in &[
                    (part[0], part[0] > 0 && !info.covered[part[0] - 1], -1.0f64),
                    (
                        *part.last().unwrap(),
                        *part.last().unwrap() < last_st && !info.covered[*part.last().unwrap() + 1],
                        1.0f64,
                    ),
                ] {
                    if !open_neighbor {
                        continue;
                    }
                    let st = &sw.st[si];
                    let y_road = road(sw, st, side * st.half);
                    let y0 = y_road - 0.05;
                    let y1 = y_road + info.kerb;
                    let (u0, u1) = if side > 0.0 {
                        (st.half, info.wall[si][k])
                    } else {
                        (-info.wall[si][k], -st.half)
                    };
                    if (u1 - u0).abs() > 1e-3 {
                        let n = mesh::norm([st.tx * sgn_t, 0.0, st.tz * sgn_t]);
                        let q = [
                            b.v(st.at(u0, y0), n, sw.tint, 0.4, [u0, y0 - st.y], StructureClass::Concrete),
                            b.v(st.at(u0, y1), n, sw.tint, 0.3, [u0, y1 - st.y], StructureClass::Concrete),
                            b.v(st.at(u1, y1), n, sw.tint, 0.3, [u1, y1 - st.y], StructureClass::Concrete),
                            b.v(st.at(u1, y0), n, sw.tint, 0.4, [u1, y0 - st.y], StructureClass::Concrete),
                        ];
                        b.quad(q, n);
                    }
                }
            }
        } else {
            mesh::strip(b, sw, idx, StructureClass::Concrete, sw.tint, &|st| walkway(sw, st, info, at(st), side));
        }
    }
    // The upper deck continues over the lower road through both mouths.
    // Each traffic level reaches daylight at a different survey station.
    if let Some(soffits) = &info.upper_soffits {
        mesh::strip(b, sw, idx, StructureClass::Concrete, sw.tint, &|st| {
            let i = at(st);
            vec![p(info.back[i][0], soffits[i], 0.3), p(-info.back[i][1], soffits[i], 0.3)]
        });
    }
    let box_section = presidio::applies(c);
    let stockton_corridor = crate::stockton_tunnel::is_stockton_bore(c);
    let wall_lights = stockton_lighting::applies(c) || (stockton_corridor && !stockton_lighting::explicitly_off());
    let lining = if box_section || info.plaza_soffit.is_some() { sw.tint } else { TILE_TINT };
    // the bore.
    for (a, z) in stretches(info, idx, true) {
        let part = &idx[a..=z];
        if stockton_corridor {
            crate::stockton_tunnel::bore_lining(b, sw, c, part, info, lod);
            continue;
        }
        if wall_lights {
            stockton_lighting::lining(b, sw, part, info, lod);
            continue;
        }
        if let Some(shape) = island_lighting::applies(info) {
            let outline = |st: &Station| bore_outline(sw, st, info, at(st), lod, false);
            if matches!(shape, IslandTunnelSection::Vault { .. }) {
                // Lower wall facing stops at the spring of the concrete vault.
                mesh::strip(b, sw, part, StructureClass::Concrete, TILE_TINT, &|st| outline(st)[..2].to_vec());
                if island_lighting::smooth_vault() {
                    island_lighting::vault(b, sw, part, shape, &outline);
                } else {
                    mesh::strip(b, sw, part, StructureClass::Concrete, sw.tint, &|st| {
                        let points = outline(st);
                        points[1..points.len()-1].to_vec()
                    });
                }
                mesh::strip(b, sw, part, StructureClass::Concrete, TILE_TINT, &|st| {
                    let points = outline(st);
                    points[points.len()-2..].to_vec()
                });
            } else {
                mesh::strip(b, sw, part, StructureClass::Concrete, sw.tint, &outline);
            }
            if lod < 2 { island_lighting::strips(b, c, sw, part, info, shape); }
            continue;
        }
        mesh::strip(b, sw, part, StructureClass::Concrete, lining, &|st| bore_outline(sw, st, info, at(st), lod, box_section));
        if lod < 2 && !box_section && info.plaza_soffit.is_none() {
            mesh::strip(b, sw, part, StructureClass::Metal, LUMINAIRE_RGB, &|st| luminaire(st, info, at(st)));
        }
    }
    if wall_lights && lod < 2 {
        stockton_lighting::fixtures(b, c, sw, info, idx);
    }
    if box_section && lod < 2 {
        presidio::ceiling_lights(b, c, sw, idx);
    }
    if lod < 2 && let Some(soffit) = info.plaza_soffit {
        let range = sw.st[idx[0]].s..sw.st[*idx.last().unwrap()].s;
        for light in lights(c, sw).into_iter().filter(|l| range.contains(&l.s)) {
            let st = Station { slope: 0., ..sw.lerp(light.s) };
            let centre = [light.pos[0], soffit, light.pos[2]];
            ceiling_fixture(b, &st, centre, 0., LIGHT_DROP_M);
        }
    }
    let r_thick = roof_thick(c, info);
    // Flush sub-road asphalt median floor apron & portal floor skirts sealing the full
    // underpass width (+0.8 m lateral margin) and extending longitudinally +14.5 m past
    // both paved ends (well past the TerrainCut canopy opening), drawn in matching roadway
    // asphalt (`StructureClass::DeckSurface`, `sw.asphalt`) and tucked cleanly below
    // adjacent approach asphalt so zero bright concrete slab pokes above curved roads and
    // zero black sky void can peek through `TerrainCut`.
    if bridge_underpass {
        let drop = 0.055 + 0.025 * (c.id % 2) as f64;
        let pad_lat = 0.8;
        let mid_asphalt = sw.asphalt.first().copied().unwrap_or([88, 90, 94]);
        mesh::strip(b, sw, idx, StructureClass::DeckSurface, mid_asphalt, &|st| {
            let i = at(st);
            let y = road(sw, st, st.half).min(road(sw, st, -st.half)) - drop;
            vec![
                p(-(info.back[i][1] + pad_lat), y, 0.0),
                p(info.back[i][0] + pad_lat, y, 0.0),
            ]
        });
        let last_st = sw.st.len() - 1;
        for &(end_idx, end_st, out_t) in &[(0usize, 0usize, -1.0f64), (1usize, last_st, 1.0f64)] {
            let at_end = if end_idx == 0 {
                !idx.is_empty() && idx[0] == 0
            } else {
                idx.last().copied() == Some(last_st)
            };
            if !at_end || sw.ends[end_idx] != crate::EndKind::Paved {
                continue;
            }
            let st = &sw.st[end_st];
            let end_asphalt = if end_idx == 0 {
                sw.asphalt.first().copied().unwrap_or(mid_asphalt)
            } else {
                sw.asphalt.last().copied().unwrap_or(mid_asphalt)
            };
            let y0 = road(sw, st, st.half).min(road(sw, st, -st.half)) - (drop + 0.06);
            let u_lo = -(info.back[end_st][1] + pad_lat);
            let u_hi = info.back[end_st][0] + pad_lat;
            // Stay safely below curved approach street asphalt (never project steep portal
            // tangent slopes upward through sag curves) while sealing the full `TerrainCut`
            // opening (`PORTAL_OPEN_M + 4.5 m`) with matching dark roadway asphalt.
            let up: V3 = [0.0, 1.0, 0.0];
            let rings: [(f64, f64); 3] = [(0.0, 0.0), (PORTAL_OPEN_M + 1.5, 0.08), (PORTAL_OPEN_M + 4.5, 0.22)];
            let pt = |d: f64, dip: f64, u: f64| -> V3 {
                [
                    st.x + st.ox * u + st.tx * out_t * d,
                    y0 - dip,
                    st.z + st.oz * u + st.tz * out_t * d,
                ]
            };
            for pair in rings.windows(2) {
                let (d0, dip0) = pair[0];
                let (d1, dip1) = pair[1];
                let s0 = st.s + out_t * d0;
                let s1 = st.s + out_t * d1;
                let q = [
                    b.v(pt(d0, dip0, u_lo), up, end_asphalt, 0.0, [s0, u_lo], StructureClass::DeckSurface),
                    b.v(pt(d0, dip0, u_hi), up, end_asphalt, 0.0, [s0, u_hi], StructureClass::DeckSurface),
                    b.v(pt(d1, dip1, u_hi), up, end_asphalt, 0.0, [s1, u_hi], StructureClass::DeckSurface),
                    b.v(pt(d1, dip1, u_lo), up, end_asphalt, 0.0, [s1, u_lo], StructureClass::DeckSurface),
                ];
                b.quad(q, up);
            }
        }
    } else if fix_on {
        // Solid concrete median divider floor apron bridging non-bridge twin parallel bores
        // inside covered stretches so terrain canopy cuts never expose open sky in the median.
        for (a, z) in stretches(info, idx, true) {
            let part = &idx[a..=z];
            for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
                let wide_median = part.iter().any(|&si| info.twin[si][k] && info.back[si][k] - info.wall[si][k] > WALL_M + 0.05);
                if !wide_median {
                    continue;
                }
                mesh::strip(b, sw, part, StructureClass::Concrete, sw.tint, &|st| {
                    let i = at(st);
                    let y = road(sw, st, side * st.half) + info.kerb;
                    let w = info.wall[i][k];
                    let bk = info.back[i][k] + 0.05;
                    if side > 0.0 {
                        vec![p(w, y, 0.45), p(bk, y, 0.45)]
                    } else {
                        vec![p(-bk, y, 0.45), p(-w, y, 0.45)]
                    }
                });
            }
        }
    }
    // the open cut's walls (stage A9: with a coping).
    for (a, z) in stretches(info, idx, false) {
        let part = &idx[a..=z];
        for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
            // For shallow bridge underpasses between parallel twin bores, keep the open
            // approach center median flush at road grade instead of extruding a bulky
            // half-height concrete stump + overhanging coping in front of the center pier.
            if bridge_underpass && part.iter().all(|&si| is_median_twin(info, &sw.st[si], si, k)) {
                continue;
            }
            mesh::strip(b, sw, part, StructureClass::Concrete, sw.tint, &|st| cut_wall(sw, st, info, at(st), side));
            if lod < 2 && !matches!(info.island_section, Some(crate::IslandTunnelSection::Flat { .. })) {
                mesh::strip(b, sw, part, StructureClass::Concrete, sw.tint, &|st| coping(sw, st, info, at(st), side));
            }
            // Close the exposed bullnose end of a wide twin-bore median divider island
            // where an open approach cut meets the adjoining surface street approach.
            if fix_on && !bridge_underpass {
                let last_st = sw.st.len() - 1;
                for &(end_pos, end_st, sgn_t) in &[(part[0], 0usize, -1.0f64), (*part.last().unwrap(), last_st, 1.0f64)] {
                    if end_pos != end_st || info.covered[end_pos] {
                        continue;
                    }
                    if !info.twin[end_pos][k] || info.back[end_pos][k] - info.wall[end_pos][k] <= WALL_M + 0.05 {
                        continue;
                    }
                    let st = &sw.st[end_pos];
                    let wy = road(sw, st, side * st.half) + info.kerb;
                    let top = info.beside[end_pos][k].max(wy) + PARAPET_M;
                    let base = info.beside[end_pos][k].min(wy).min(st.y - CUT_BELOW_M) - EMBED_M;
                    let (u0, u1) = if side > 0.0 {
                        (info.wall[end_pos][k], info.back[end_pos][k])
                    } else {
                        (-info.back[end_pos][k], -info.wall[end_pos][k])
                    };
                    let n = mesh::norm([st.tx * sgn_t, 0.0, st.tz * sgn_t]);
                    let q = [
                        b.v(st.at(u0, base), n, sw.tint, 0.5, [u0, base - st.y], StructureClass::Concrete),
                        b.v(st.at(u0, top), n, sw.tint, 0.35, [u0, top - st.y], StructureClass::Concrete),
                        b.v(st.at(u1, top), n, sw.tint, 0.35, [u1, top - st.y], StructureClass::Concrete),
                        b.v(st.at(u1, base), n, sw.tint, 0.5, [u1, base - st.y], StructureClass::Concrete),
                    ];
                    b.quad(q, n);
                }
            }
        }
    }
    let lining = lining_start..b.m.indices.len();
    let canopy_for = |k: usize| -> f64 {
        if !fix_on {
            return PORTAL_OPEN_M;
        }
        let (cov_len, two_portals) = covered_stretch_bounds(sw, info, k);
        let limit = if two_portals { cov_len * 0.5 } else { cov_len };
        PORTAL_OPEN_M.min(limit).max(0.2)
    };
    // portals: a step from an open station to a covered one (or back), plus
    // direct Bridge <-> Tunnel portal handoffs at covered chain ends.
    for q in 0..idx.len().saturating_sub(1) {
        let (i, j) = (idx[q], idx[q + 1]);
        if info.covered[i] == info.covered[j] {
            continue;
        }
        let (k, open_dir) = if info.covered[j] { (j, -1.0) } else { (i, 1.0) };
        portal(b, sw, c, &sw.st[k], info, k, open_dir, lod, box_section, canopy_for(k), r_thick);
    }
    if info.bridge_handoff[0] && !idx.is_empty() && idx[0] == 0 && info.covered[0] {
        portal(b, sw, c, &sw.st[0], info, 0, -1.0, lod, box_section, canopy_for(0), r_thick);
    }
    if info.bridge_handoff[1] {
        let last_st = sw.st.len() - 1;
        if idx.last().copied() == Some(last_st) && info.covered[last_st] {
            portal(b, sw, c, &sw.st[last_st], info, last_st, 1.0, lod, box_section, canopy_for(last_st), r_thick);
        }
    }
    lining
}

/// The sweep station index of a station value (the strip hands out
/// stations by value).
pub(crate) fn station_index(sw: &Sweep, st: &Station) -> usize {
    match sw.st.binary_search_by(|t| t.s.total_cmp(&st.s)) {
        Ok(i) => i,
        Err(i) => i.min(sw.st.len() - 1),
    }
}

/// A portal headwall at sweep station `i` (the bore's first covered
/// station), facing the open side (`open_dir`: +1 toward increasing
/// station): the face over and beside the bore's mouth up to a parapet over
/// the hillside, out to its wings (to the middle where a twin bore is
/// beside it), its top, and its two ends; its back is in the hill.
#[allow(clippy::too_many_arguments)]
fn portal(b: &mut Builder, sw: &Sweep, c: &Chain, st: &Station, info: &TunnelInfo, i: usize, open_dir: f64, lod: u8, box_section: bool, canopy_len: f64, roof_thick: f64) {
    let t = mesh::norm([st.tx, 0.0, st.tz]);
    let out: V3 = mesh::scale(t, open_dir);
    // (its top and ends reach back over the bore as a canopy, over the
    // ground the terrain leaves out there: `TerrainCut::canopy`, clamped
    // to the covered stretch so it never shoots past the far portal.)
    let back: V3 = mesh::scale(t, -open_dir * canopy_len);
    let wing = |k: usize| if info.twin[i][k] { info.back[i][k] } else { info.wall[i][k] + WING_M };
    let (wp, wn) = (wing(0), wing(1));
    let ring = bore_outline(sw, st, info, i, lod, box_section);
    // the hillside over the face: the highest ground beside and over it.
    let roof = info.crown_y(st.y) + roof_thick;
    // The lower portal ends at the intermediate slab. The upper headwall
    // carries the hillside above the westbound road in this shared opening.
    let top = if info.plaza_soffit.is_some() || matches!(info.island_section, Some(crate::IslandTunnelSection::Flat { .. })) {
        roof
    } else {
        info.beside[i][0].max(info.beside[i][1]).max(roof) + PARAPET_M
    };
    let base = |y: f64| {
        let foot = y.min(st.y - CUT_BELOW_M) - EMBED_M;
        info.upper_soffits.as_ref().map_or(foot, |soffits| foot.max(soffits[i]))
    };
    let rgb = sw.tint;
    let at = |u: f64, y: f64| st.at(u, y);
    let v = |b: &mut Builder, q: V3, n: V3, u: f64, y: f64| b.v(q, n, rgb, 0.35, [u, y - st.y], StructureClass::Concrete);
    // over the opening: a strip between its outline and the top.
    for pair in ring.windows(2) {
        let (a, c) = (pair[0], pair[1]);
        let q = [v(b, at(a.u, a.y), out, a.u, a.y), v(b, at(a.u, top), out, a.u, top), v(b, at(c.u, top), out, c.u, top), v(b, at(c.u, c.y), out, c.u, c.y)];
        b.quad(q, out);
    }
    // beside it, out to the wings, from under the ground to the top.
    let (first, last) = (ring[0], *ring.last().unwrap());
    for (edge, far) in [(first, wp), (last, -wn)] {
        let y0 = base(edge.y.min(st.y));
        let q = [v(b, at(edge.u, y0), out, edge.u, y0), v(b, at(edge.u, top), out, edge.u, top), v(b, at(far, top), out, far, top), v(b, at(far, y0), out, far, y0)];
        b.quad(q, out);
    }
    // the top, back into the hill.
    let up = [0.0, 1.0, 0.0];
    let tq = |u: f64| mesh::add(at(u, top), back);
    let q = [v(b, at(wp, top), up, wp, top), v(b, at(-wn, top), up, -wn, top), v(b, tq(-wn), up, -wn, top), v(b, tq(wp), up, wp, top)];
    b.quad(q, up);
    // its two ends (stage A9: also where it meets a twin's at the middle,
    // whose portal may stand further in or out: the step between the two
    // headwalls is closed; where they stand together it is hidden between them).
    for (sgn, u) in [(1.0, wp), (-1.0, -wn)] {
        let n = mesh::norm([st.nx * sgn, 0.0, st.nz * sgn]);
        let y0 = base(st.y);
        let q = [v(b, at(u, y0), n, u, y0), v(b, at(u, top), n, u, top), v(b, mesh::add(at(u, top), back), n, u, top), v(b, mesh::add(at(u, y0), back), n, u, y0)];
        b.quad(q, n);
    }
    // stage A9: the bore's own arch at its mouth (each of twin bores its
    // own, the centre wall kept): a band of `ARCH_W_M` round the opening
    // from the walkways up the jambs and over the vault, standing
    // `ARCH_PROUD_M` proud of the face, and its coping along the top.
    // Stockton Tunnel's south portal swaps this crude protruding ring for the
    // authored 1914 Beaux-Arts triple-arch limestone portal hero.
    if lod < 2 && info.plaza_soffit.is_none() && !crate::stockton_tunnel::is_south_portal(c, out) {
        let arch = |k: usize| if info.twin[i][k] { (info.back[i][k] - info.wall[i][k]).clamp(0.0, ARCH_W_M) } else { ARCH_W_M };
        portal_arch(b, st, &ring, out, rgb, arch(0), arch(1));
        let (c, h) = (crate::walls::COPING_OUT_M, crate::walls::COPING_H_M);
        let fw = mesh::scale(out, c);
        let bk = mesh::scale(t, -open_dir * (crate::tunnel::WALL_M - c).max(0.0));
        let cq = |b: &mut Builder, uu: f64, y: f64, d: V3, n: V3| v(b, mesh::add(at(uu, y), d), n, uu, y);
        // its front, top and back (the ends inside the hill or the twin's coping).
        let (u0, u1) = (wp + if info.twin[i][0] { 0.0 } else { c }, -wn - if info.twin[i][1] { 0.0 } else { c });
        let front = [cq(b, u0, top - 0.02, fw, out), cq(b, u0, top + h, fw, out), cq(b, u1, top + h, fw, out), cq(b, u1, top - 0.02, fw, out)];
        b.quad(front, out);
        let up = [0.0, 1.0, 0.0];
        let tq = [cq(b, u0, top + h, fw, up), cq(b, u1, top + h, fw, up), cq(b, u1, top + h, bk, up), cq(b, u0, top + h, bk, up)];
        b.quad(tq, up);
        let inn = mesh::scale(out, -1.0);
        let bq = [cq(b, u0, top + h, bk, inn), cq(b, u1, top + h, bk, inn), cq(b, u1, top - 0.02, bk, inn), cq(b, u0, top - 0.02, bk, inn)];
        b.quad(bq, inn);
    }
}

/// The arch band round a portal's opening `ring` (its outline in the face:
/// lateral offset, height), `w0` / `w1` wide on the +n / -n jamb and over
/// the vault, standing `ARCH_PROUD_M` toward `out` from the face.
fn portal_arch(b: &mut Builder, st: &Station, ring: &[P], out: V3, rgb: [u8; 3], w0: f64, w1: f64) {
    let n = ring.len();
    if n < 3 {
        return;
    }
    // the opening's middle (its half height over the crown's line) the band stands away from.
    let (umid, ymid) = ((ring[0].u + ring[n - 1].u) / 2.0, (ring[0].y + ring.iter().map(|q| q.y).fold(f64::NEG_INFINITY, f64::max)) / 2.0);
    // each point's direction away from the opening (in the face: lateral, up), its band width.
    let dirs: Vec<(f64, f64)> = (0..n)
        .map(|k| {
            let (a, c) = (ring[k.saturating_sub(1)], ring[(k + 1).min(n - 1)]);
            let (du, dy) = (c.u - a.u, c.y - a.y);
            let mut d = (dy, -du);
            let (mu, my) = (ring[k].u - umid, ring[k].y - ymid);
            if d.0 * mu + d.1 * my < 0.0 {
                d = (-d.0, -d.1);
            }
            let l = d.0.hypot(d.1).max(1e-9);
            (d.0 / l, d.1 / l)
        })
        .collect();
    let width = |k: usize| {
        let t = k as f64 / (n - 1) as f64;
        // the +n half of the outline is first: its jamb's width, then the -n jamb's.
        if t < 0.5 { w0 } else { w1 }
    };
    let at = |u: f64, y: f64, d: f64| mesh::add(st.at(u, y), mesh::scale(out, d));
    let inner: Vec<(f64, f64)> = ring.iter().map(|q| (q.u, q.y)).collect();
    let outer: Vec<(f64, f64)> = (0..n).map(|k| (ring[k].u + dirs[k].0 * width(k), ring[k].y + dirs[k].1 * width(k))).collect();
    let face_n = |k: usize, sgn: f64| mesh::norm([st.ox * dirs[k].0 * sgn, dirs[k].1 * sgn, st.oz * dirs[k].0 * sgn]);
    let vv = |b: &mut Builder, p: V3, nn: V3, uv: [f64; 2], wear: f64| b.v(p, nn, rgb, wear, uv, StructureClass::Concrete);
    for k in 0..n - 1 {
        let (a, c) = (k, k + 1);
        // the front.
        let q = [
            vv(b, at(inner[a].0, inner[a].1, ARCH_PROUD_M), out, [inner[a].0, inner[a].1 - st.y], 0.35),
            vv(b, at(outer[a].0, outer[a].1, ARCH_PROUD_M), out, [outer[a].0, outer[a].1 - st.y], 0.35),
            vv(b, at(outer[c].0, outer[c].1, ARCH_PROUD_M), out, [outer[c].0, outer[c].1 - st.y], 0.35),
            vv(b, at(inner[c].0, inner[c].1, ARCH_PROUD_M), out, [inner[c].0, inner[c].1 - st.y], 0.35),
        ];
        b.quad(q, out);
        // its inner edge (toward the opening) and outer edge.
        for (pts, sgn) in [(&inner, -1.0), (&outer, 1.0)] {
            let (na, nc) = (face_n(a, sgn), face_n(c, sgn));
            let q = [
                vv(b, at(pts[a].0, pts[a].1, 0.0), na, [pts[a].0, pts[a].1 - st.y], 0.4),
                vv(b, at(pts[a].0, pts[a].1, ARCH_PROUD_M), na, [pts[a].0, pts[a].1 - st.y], 0.4),
                vv(b, at(pts[c].0, pts[c].1, ARCH_PROUD_M), nc, [pts[c].0, pts[c].1 - st.y], 0.4),
                vv(b, at(pts[c].0, pts[c].1, 0.0), nc, [pts[c].0, pts[c].1 - st.y], 0.4),
            ];
            b.quad(q, mesh::add(na, nc));
        }
    }
    // the band's feet at the walkways.
    for k in [0, n - 1] {
        let down = [0.0, -1.0, 0.0];
        let q = [
            vv(b, at(inner[k].0, inner[k].1, 0.0), down, [inner[k].0, 0.0], 0.5),
            vv(b, at(inner[k].0, inner[k].1, ARCH_PROUD_M), down, [inner[k].0, ARCH_PROUD_M], 0.5),
            vv(b, at(outer[k].0, outer[k].1, ARCH_PROUD_M), down, [outer[k].0, ARCH_PROUD_M], 0.5),
            vv(b, at(outer[k].0, outer[k].1, 0.0), down, [outer[k].0, 0.0], 0.5),
        ];
        b.quad(q, down);
    }
}

/// The lights of a covered bore (`StructureWorld::tunnel_lights`): every
/// `LIGHT_PITCH_M` along its covered stretches, from half a pitch in, under
/// the crown.
pub(crate) fn lights(c: &Chain, sw: &Sweep) -> Vec<crate::TunnelLight> {
    if crate::fillmore_bridge::active() && crate::fillmore_bridge::is_geary_bore(c) {
        return crate::fillmore_bridge::geary_bore_lights(c, sw);
    }
    let groups = light_groups(c, sw);
    let wall_lights = stockton_lighting::applies(c)
        || (crate::stockton_tunnel::is_stockton_bore(c) && !stockton_lighting::explicitly_off());
    if wall_lights && let Some(info) = &sw.tunnel {
        return stockton_lighting::rows(sw, info, groups);
    }
    if let Some((info, shape)) = sw.tunnel.as_ref().and_then(|info| Some((info, island_lighting::applies(info)?))) {
        return groups.into_iter().flat_map(|group| {
            let st = sw.lerp(group.s);
            let walls = info.wall[station_index(sw, &st)];
            island_lighting::rows(shape, &st, walls).map(|[u,y]| crate::TunnelLight {
                pos: st.at(u, y),
                flux_share: 0.5,
                ..group
            })
        }).collect();
    }
    if !presidio::applies(c) { return groups; }
    groups.into_iter().flat_map(|group| {
        let st = sw.lerp(group.s);
        presidio::fixture_offsets(&st, &group).map(|u| crate::TunnelLight {
            pos: st.at(u, group.pos[1]),
            flux_share: 0.25,
            ..group
        })
    }).collect()
}

fn light_groups(c: &Chain, sw: &Sweep) -> Vec<crate::TunnelLight> {
    let Some(info) = sw.tunnel.as_ref() else { return vec![] };
    let mut out = vec![];
    let n = sw.st.len();
    let mut i = 0;
    while i < n {
        if !info.covered[i] {
            i += 1;
            continue;
        }
        let a = i;
        while i + 1 < n && info.covered[i + 1] {
            i += 1;
        }
        let (s0, s1) = (sw.st[a].s, sw.st[i].s);
        let mut s = s0 + LIGHT_PITCH_M / 2.0;
        while s < s1 {
            let st = sw.lerp(s);
            let y = info.crown_y(st.y) - LIGHT_DROP_M;
            let k = station_index(sw, &st).min(n - 1);
            let (uc, a) = crown_of(info.wall[k]);
            let q = st.at(uc, y);
            out.push(crate::TunnelLight { chain: c.id, s, pos: q, half_width: a, floor: st.y, flux_share: 1.0 });
            s += LIGHT_PITCH_M;
        }
        i += 1;
    }
    out
}

/// The covered stretches of a tunnel chain (`StructureWorld::bore_at`):
/// each one's stations (centreline, normal, roadway height, the inside's
/// reach to the wall backs either side) and which of its ends is a portal
/// (a covered station beside an open one: daylight comes in there; a
/// covered chain end goes on into another structure).
pub(crate) fn bores(c: &Chain, sw: &Sweep) -> Vec<crate::Bore> {
    let Some(info) = sw.tunnel.as_ref() else { return vec![] };
    let n = sw.st.len();
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        if !info.covered[i] {
            i += 1;
            continue;
        }
        let a = i;
        while i + 1 < n && info.covered[i + 1] {
            i += 1;
        }
        if i > a {
            let points: Vec<crate::BorePoint> = (a..=i).map(|k| {
                let st = &sw.st[k];
                crate::BorePoint { x: st.x, z: st.z, s: st.s, y: st.y, nx: st.ox, nz: st.oz, reach: info.back[k] }
            }).collect();
            let (mut mn, mut mx) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for p in &points {
                let r = p.reach[0].max(p.reach[1]) * (p.nx.hypot(p.nz)).max(1.0);
                mn = [mn[0].min(p.x - r), mn[1].min(p.z - r)];
                mx = [mx[0].max(p.x + r), mx[1].max(p.z + r)];
            }
            out.push(crate::Bore {
                chain: c.id,
                island_section: info.island_section,
                plaza_soffit: info.plaza_soffit,
                s0: sw.st[a].s,
                s1: sw.st[i].s,
                portal: [a > 0 || info.bridge_handoff[0], i + 1 < n || info.bridge_handoff[1]],
                points,
                min: mn,
                max: mx,
            });
        }
        i += 1;
    }
    out
}

/// The ground the open stretches of a tunnel cut through
/// (`StructureWorld::terrain_cuts`): one ring per open stretch whose drawn
/// ground beside it stands over the roadway somewhere, out to the walls'
/// backs, from the open stretch's first station to its last (a portal's
/// face, or the street at the chain's end).
pub(crate) fn cuts(c: &Chain, sw: &Sweep) -> Vec<crate::TerrainCut> {
    let Some(info) = sw.tunnel.as_ref() else { return vec![] };
    let n = sw.st.len();
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        if info.covered[i] {
            i += 1;
            continue;
        }
        let a = i;
        while i + 1 < n && !info.covered[i + 1] {
            i += 1;
        }
        // reach the portal face (the next or previous covered station) too.
        let (lo, hi) = (a.saturating_sub(1), (i + 1).min(n - 1));
        let span = &sw.st[lo..=hi];
        let intrudes = (lo..=hi).any(|k| info.beside[k][0].max(info.beside[k][1]) > sw.st[k].y - CUT_BELOW_M);
        if span.len() >= 2 && intrudes {
            // past an end at the street, on over the street's own stub by
            // PORTAL_OPEN_M (the drawn ground there slopes from the street held
            // under it up to the hillside over the bore across one whole cell).
            let past = |k: usize, sgn: f64| {
                let st = &sw.st[k];
                let (dx, dz) = (st.tx * PORTAL_OPEN_M * sgn, st.tz * PORTAL_OPEN_M * sgn);
                ([st.x + st.ox * info.back[k][0] + dx, st.z + st.oz * info.back[k][0] + dz], [st.x - st.ox * info.back[k][1] + dx, st.z - st.oz * info.back[k][1] + dz])
            };
            let mut left: Vec<[f64; 2]> = (lo..=hi).map(|k| sw.st[k].at(info.back[k][0], 0.0)).map(|q| [q[0], q[2]]).collect();
            let mut right: Vec<[f64; 2]> = (lo..=hi).map(|k| sw.st[k].at(-info.back[k][1], 0.0)).map(|q| [q[0], q[2]]).collect();
            let mut floor = span.iter().map(|st| st.y).fold(f64::INFINITY, f64::min);
            if lo == 0 && sw.ends[0] == crate::EndKind::Paved {
                let (l, r) = past(0, -1.0);
                left.insert(0, l);
                right.insert(0, r);
                floor = floor.min(c.ends[0].fixed.unwrap_or(floor));
            }
            if hi == n - 1 && sw.ends[1] == crate::EndKind::Paved {
                let (l, r) = past(n - 1, 1.0);
                left.push(l);
                right.push(r);
                floor = floor.min(c.ends[1].fixed.unwrap_or(floor));
            }
            let floor = floor - CUT_BELOW_M;
            let mut ring = left;
            ring.extend(right.into_iter().rev());
            let (mut mn, mut mx) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for q in &ring {
                mn = [mn[0].min(q[0]), mn[1].min(q[1])];
                mx = [mx[0].max(q[0]), mx[1].max(q[1])];
            }
            out.push(crate::TerrainCut { chain: c.id, s0: span[0].s, s1: span[span.len() - 1].s, ring, floor, min: mn, max: mx, canopy: false, buried_roof: None });
            // each portal's canopy: up to PORTAL_OPEN_M back over the bore (clamped
            // to the covered stretch length when underpass-bridge-fix is enabled), out
            // to the headwall's wings.
            let fix_on = crate::underpass_bridge_fix_enabled();
            let r_thick = roof_thick(c, info);
            for (face, into) in [(lo, -1.0), (hi, 1.0)] {
                if !info.covered[face] {
                    continue;
                }
                let s0 = sw.st[face].s;
                let reach = if fix_on {
                    let (cov_len, two_portals) = covered_stretch_bounds(sw, info, face);
                    let limit = if two_portals { cov_len * 0.5 } else { cov_len };
                    PORTAL_OPEN_M.min(limit).max(0.2)
                } else {
                    PORTAL_OPEN_M
                };
                let s1 = (s0 + into * reach).clamp(sw.st[0].s, sw.st[n - 1].s);
                let k = 6;
                let wing = |q: usize| [0, 1].map(|j| if info.twin[q][j] { info.back[q][j] } else { info.wall[q][j] + WING_M });
                let w = wing(face);
                let pts: Vec<crate::sweep::Station> = (0..=k).map(|m| sw.lerp(s0 + (s1 - s0) * m as f64 / k as f64)).collect();
                let mut ring: Vec<[f64; 2]> = pts.iter().map(|st| st.at(w[0], 0.0)).map(|q| [q[0], q[2]]).collect();
                ring.extend(pts.iter().rev().map(|st| st.at(-w[1], 0.0)).map(|q| [q[0], q[2]]));
                let (mut mn, mut mx) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
                for q in &ring {
                    mn = [mn[0].min(q[0]), mn[1].min(q[1])];
                    mx = [mx[0].max(q[0]), mx[1].max(q[1])];
                }
                let floor = sw.st[face].y - CUT_BELOW_M;
                let buried_roof = info.plaza_soffit.map(|top| top + r_thick).or_else(|| match info.island_section {
                    Some(shape @ crate::IslandTunnelSection::Flat { .. }) if crate::stacked_portal_cover() => {
                        Some(pts.iter().map(|p| p.y + shape.crown() + ROOF_M).fold(f64::NEG_INFINITY, f64::max))
                    }
                    _ => None,
                });
                out.push(crate::TerrainCut { chain: c.id, s0: s0.min(s1), s1: s0.max(s1), ring, floor, min: mn, max: mx, canopy: true, buried_roof });
            }
        }
        i += 1;
    }
    // Emit portal canopies for direct Bridge <-> Tunnel handoffs where the bore
    // meets the bridge deck at the covered chain endpoint with no open cut.
    for (end_idx, face, into) in [(0usize, 0usize, 1.0f64), (1usize, n.saturating_sub(1), -1.0f64)] {
        if !info.bridge_handoff[end_idx] || n < 2 || !info.covered[face] {
            continue;
        }
        let s0 = sw.st[face].s;
        let s1 = (s0 + into * PORTAL_OPEN_M).clamp(sw.st[0].s, sw.st[n - 1].s);
        let k = 6;
        let wing = |q: usize| [0, 1].map(|j| if info.twin[q][j] { info.back[q][j] } else { info.wall[q][j] + WING_M });
        let w = wing(face);
        let pts: Vec<crate::sweep::Station> = (0..=k).map(|m| sw.lerp(s0 + (s1 - s0) * m as f64 / k as f64)).collect();
        let mut ring: Vec<[f64; 2]> = pts.iter().map(|st| st.at(w[0], 0.0)).map(|q| [q[0], q[2]]).collect();
        ring.extend(pts.iter().rev().map(|st| st.at(-w[1], 0.0)).map(|q| [q[0], q[2]]));
        let (mut mn, mut mx) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for q in &ring {
            mn = [mn[0].min(q[0]), mn[1].min(q[1])];
            mx = [mx[0].max(q[0]), mx[1].max(q[1])];
        }
        let floor = sw.st[face].y - CUT_BELOW_M;
        let buried_roof = Some(pts.iter().map(|p| info.crown_y(p.y) + ROOF_M).fold(f64::NEG_INFINITY, f64::max));
        out.push(crate::TerrainCut { chain: c.id, s0: s0.min(s1), s1: s0.max(s1), ring, floor, min: mn, max: mx, canopy: true, buried_roof });
    }
    out
}

#[cfg(test)]
mod underpass_bridge_tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    static SWITCH_LOCK: Mutex<()> = Mutex::new(());

    struct FixGuard;
    impl Drop for FixGuard {
        fn drop(&mut self) {
            crate::set_underpass_bridge_fix_local(None);
            crate::set_fillmore_geary_detail_local(None);
        }
    }

    /// The parking aisle under a deck by the northern waterfront (way 1157518702):
    /// the box under the deck keeps a 20 ft box truck's height.
    #[test]
    fn a_bore_under_a_narrow_deck_keeps_the_truck_height() {
        let _lock = SWITCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = FixGuard;
        let paths = eo_data::DataPaths::discover().expect("repository data");
        let mut city = eo_data::City::load(&paths).expect("city");
        let in_win = |x: f64, z: f64| (-750.0..=-150.0).contains(&x) && (-3300.0..=-2800.0).contains(&z);
        city.buildings.retain(|b| b.ring.iter().any(|p| in_win(p[0] as f64, p[1] as f64)));
        city.roads.retain(|r| r.points.iter().any(|p| in_win(p[0] as f64, p[1] as f64)));
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).expect("elevation"));
        let o = eo_street::StreetOptions::load().expect("street options");
        let mut sc = eo_street::StreetCity::load().expect("street city");
        sc.segments.retain(|s| s.points.iter().any(|p| in_win(p[0], p[1])));
        sc.intersections.retain(|n| in_win(n.x, n.z));
        sc.crossings.retain(|c| c.0.iter().any(|p| in_win(p[0], p[1])));
        sc.crossing_nodes.retain(|n| in_win(n.0[0], n.0[1]));
        let plan = eo_street::plan::build_plan(&sc, &o);
        let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let streets = eo_street::StreetWorld::from_plan(o, sc, plan, eo_street::Terrain { grid, carpet_lift: lift }, eo_street::BuildingIndex::new(rings));
        let ca = eo_data::CaStandards::load(&paths).expect("standards");
        let opts = crate::StructureOptions { tunnels: true, ..crate::StructureOptions::default() };
        let joined = crate::build_joined(&streets, &city, &ca, eo_landmarks::LandmarksJs::get(), opts).expect("build_joined");
        let audits = joined.structures.audit_tunnel_headroom(3.66, 2.44);
        let low = audits.iter().find(|a| a.way == "1157518702").expect("the parking aisle's bore is built");
        assert!(low.clears_vehicle, "min {:.3} m at s={:.1}, u={:.2}", low.min_headroom_m, low.worst_s, low.worst_u);
    }

    #[test]
    fn real_sf_fillmore_bridge_and_geary_underpass_geometry_contract() {
        let _lock = SWITCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = FixGuard;
        // Crop the shipped SF city data to a 500 m window centered on Fillmore & Geary
        // (-1191, -704) so real-data verification runs in < 2 s on every PR without building
        // the entire city.
        let paths = eo_data::DataPaths::discover().expect("repository data");
        let mut city = eo_data::City::load(&paths).expect("city");
        let in_win = |x: f64, z: f64| (-1450.0..=-950.0).contains(&x) && (-950.0..=-450.0).contains(&z);
        city.buildings.retain(|b| b.ring.iter().any(|p| in_win(p[0] as f64, p[1] as f64)));
        city.roads.retain(|r| r.points.iter().any(|p| in_win(p[0] as f64, p[1] as f64)));
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).expect("elevation"));
        let mut o = eo_street::StreetOptions::load().expect("street options");
        o.underpass_bridge_fix = true;
        o.fillmore_geary_detail = true;
        let mut sc = eo_street::StreetCity::load().expect("street city");
        sc.segments.retain(|s| s.points.iter().any(|p| in_win(p[0], p[1])));
        sc.intersections.retain(|n| in_win(n.x, n.z));
        sc.crossings.retain(|c| c.0.iter().any(|p| in_win(p[0], p[1])));
        sc.crossing_nodes.retain(|n| in_win(n.0[0], n.0[1]));
        let plan = eo_street::plan::build_plan(&sc, &o);
        let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let streets = eo_street::StreetWorld::from_plan(
            o,
            sc,
            plan,
            eo_street::Terrain { grid, carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        );
        let ca = eo_data::CaStandards::load(&paths).expect("standards");
        let opts = crate::StructureOptions { tunnels: true, ..crate::StructureOptions::default() };

        crate::set_underpass_bridge_fix_local(Some(true));
        crate::set_fillmore_geary_detail_local(Some(true));
        let joined = crate::build_joined(&streets, &city, &ca, eo_landmarks::LandmarksJs::get(), opts).expect("build_joined");
        let w = &joined.structures;
        let js = joined.streets.as_ref().expect("rebuilt streets");
        let census = w.census();
        assert_eq!(census.clearance_short, 0, "clearance_short must stay 0");
        assert_eq!(census.grade_over, 0, "grade_over must stay 0");

        let find_chain = |way: &str| -> &crate::Chain {
            w.chains()
                .iter()
                .find(|c| c.pieces.iter().any(|p| p.way == way))
                .unwrap_or_else(|| panic!("chain for way {way} not found"))
        };
        let fillmore = find_chain("254466689");
        let geary_eb = find_chain("398846303");
        let geary_wb = find_chain("398846302");

        assert!(fillmore.is_built(), "Fillmore Bridge must be built");
        let f_sw = w.tiles.sweeps[fillmore.id as usize].as_ref().expect("Fillmore sweep");
        // 1. Urban street bridge with surveyed sidewalks suppresses Type 60 freeway jersey barriers.
        assert!(
            f_sw.st.iter().all(|st| st.barrier == [false, false] && st.merge_inside == [false, false]),
            "Fillmore Bridge 254466689 must suppress Type 60 jersey barriers while keeping clean flush edges"
        );
        assert!(
            w.barrier_at(fillmore.id, fillmore.length() * 0.5).is_empty(),
            "Fillmore Bridge must not report highway Type 60 barrier seats"
        );
        let mut fill_over_geary = 0usize;
        for st in &f_sw.st {
            let over_eb = geary_eb.project(st.x, st.z).1 < 6.0;
            let over_wb = geary_wb.project(st.x, st.z).1 < 6.0;
            if (over_eb || over_wb) && st.fill {
                fill_over_geary += 1;
            }
        }
        assert_eq!(fill_over_geary, 0, "Fillmore bridge must have fill=false over Geary EB/WB");

        for (label, ch) in [("Geary EB 398846303", geary_eb), ("Geary WB 398846302", geary_wb)] {
            assert!(ch.is_built(), "{label} must be built");
            let sw = w.tiles.sweeps[ch.id as usize].as_ref().expect("tunnel sweep");
            let ti = sw.tunnel.as_ref().expect("tunnel info");
            let cov_idx: Vec<usize> = ti.covered.iter().enumerate().filter(|&(_, &c)| c).map(|(i, _)| i).collect();
            let cov_s0 = cov_idx.first().map(|&i| sw.st[i].s).unwrap_or(-1.0);
            let cov_s1 = cov_idx.last().map(|&i| sw.st[i].s).unwrap_or(-1.0);
            assert!(ti.plaza_soffit.is_some(), "{label} should use bridge-underpass flat box ceiling");
            let soffit = ti.plaza_soffit.unwrap();
            let roof_top = soffit + roof_thick(ch, ti);
            let mut bore_min_deck = f64::INFINITY;
            let mut bore_center_soffit = f64::INFINITY;
            for fst in &f_sw.st {
                let d_bore = ch.project(fst.x, fst.z).1;
                if d_bore <= sw.st[sw.st.len() / 2].half + crate::tunnel::WALKWAY_M + crate::tunnel::WALL_M + 0.5 {
                    bore_min_deck = bore_min_deck.min(fst.y);
                }
                if d_bore <= sw.st[sw.st.len() / 2].half {
                    bore_center_soffit = bore_center_soffit.min(fst.y - fst.depth);
                }
            }
            assert!(cov_s1 - cov_s0 >= 14.0, "{label} covered stretch too short: {:.2}m", cov_s1 - cov_s0);
            assert!(
                roof_top <= bore_min_deck - 0.05,
                "{label} roof_top {:.3} protrudes near/above Fillmore deck over bore {:.3}",
                roof_top,
                bore_min_deck
            );
            assert!(
                bore_center_soffit >= soffit - 0.15,
                "{label} Fillmore soffit {:.3} hangs significantly below box ceiling {:.3}",
                bore_center_soffit,
                soffit
            );
        }

        // Verify all built tunnels in the window pass city-bus (3.35x2.59) and box-truck (3.66x2.44) headroom.
        for (label, vh, vw) in [("city_bus", 3.35, 2.59), ("box_truck", 3.66, 2.44)] {
            let audits = w.audit_tunnel_headroom(vh, vw);
            assert!(audits.iter().all(|a| a.clears_vehicle), "all built tunnels must pass {label} headroom");
        }

        // Probe center median under Fillmore Bridge AND across both open portal thresholds
        // (-1208..-1172), verifying: (a) solid flush road-grade floor everywhere (zero sky void),
        // and (b) zero bulky half-height concrete stump or protruding shelf in front of the center pier.
        let center_key = ((-1191.0_f64 / 128.0).floor() as i32, (-704.0_f64 / 128.0).floor() as i32);
        let probe_struct_ys = |x: f64, z: f64| -> Vec<f64> {
            let mut ys = vec![];
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let Some(m) = w.render_tile_shared((center_key.0 + dx, center_key.1 + dz), 0) else { continue };
                    for t in m.indices.chunks_exact(3) {
                        let a = m.positions[t[0] as usize].map(f64::from);
                        let b = m.positions[t[1] as usize].map(f64::from);
                        let c = m.positions[t[2] as usize].map(f64::from);
                        if let Some(y) = crate::mesh::plan_height(&[a, b, c], x, z) {
                            if y < 35.0 {
                                ys.push(y);
                            }
                        }
                    }
                }
            }
            ys
        };
        for xi in -17..=19 {
            let x = -1191.0 + xi as f64;
            let z = -704.5 + (xi as f64) * (-0.158);
            let ys = probe_struct_ys(x, z);
            assert!(!ys.is_empty(), "center median/portal at ({x:.1},{z:.1}) must have solid floor (zero sky void)");
        }
        // Specifically verify zero bulky half-height stump/shelf in front of West & East center piers.
        for &(x, z) in &[(-1204.0, -704.0), (-1202.0, -702.0), (-1202.0, -700.5), (-1178.0, -706.5), (-1178.0, -704.5)] {
            let ys = probe_struct_ys(x, z);
            assert!(!ys.is_empty(), "portal threshold ({x:.1},{z:.1}) must have solid floor");
            let max_y = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(
                max_y <= 32.55,
                "open portal median ({x:.1},{z:.1}) must stay flush at road grade (<=32.55 m), got stump/shelf at {max_y:.2}"
            );
        }
        // Verify EB South portal threshold (where 84733273 widens into 398846303) has solid sub-road skirt.
        for &(x, z) in &[(-1204.0, -691.5), (-1202.5, -691.5), (-1176.0, -695.5)] {
            assert!(!probe_struct_ys(x, z).is_empty(), "EB outer portal shoulder ({x:.1},{z:.1}) must be sealed");
        }

        // Verify all 4 sunken Geary approaches clip their trench-side walk to <= 0.50 m and get full-height Cut walls.
        let mut clipped_approaches = 0usize;
        for (ei, e) in js.plan.entries.iter().enumerate() {
            let g = &js.geoms[ei];
            if g.stations.is_empty() { continue; }
            let seg = &js.city.segments[e.road];
            if seg.street_name != "Geary Boulevard" || e.walks[0] < 4.8 { continue; }
            let y_min = g.datums.iter().copied().fold(f64::INFINITY, f64::min);
            if y_min > 34.0 { continue; }
            let w0_min = (0..g.stations.len()).map(|i| g.walk_at(0, i, e.walks[0])).fold(f64::INFINITY, f64::min);
            assert!(w0_min <= 0.50, "sunken Geary approach {} must clip trench walk, got {w0_min:.2}", seg.id);
            clipped_approaches += 1;
        }
        assert!(clipped_approaches >= 4, "expected all 4 sunken Geary approaches clipped, got {clipped_approaches}");

        // Verify terrain carpet never bulges above east WB Geary approach 8919251's clipped trench curb.
        assert!(
            js.carpet_y(-1160.0, -718.9) < 32.95 && js.carpet_y(-1145.0, -721.3) < 34.40,
            "8 m terrain carpet must stay below 8919251's trench curb (no sloped dirt mound)"
        );

        let geary_cut_walls: Vec<&crate::walls::Wall> = w
            .tiles
            .walls
            .iter()
            .filter(|wall| {
                wall.kind == crate::walls::Kind::Cut
                    && wall.secs.first().is_some_and(|s0| (-1320.0..=-1060.0).contains(&s0.p[0]) && (-760.0..=-650.0).contains(&s0.p[1]))
            })
            .collect();
        assert!(geary_cut_walls.len() >= 4, "expected Cut retaining walls on all 4 sunken Geary approaches, got {}", geary_cut_walls.len());
        for wall in &geary_cut_walls {
            let min_top = wall.secs.iter().map(|s| s.top).fold(f64::INFINITY, f64::min);
            assert!(min_top >= 36.5, "all 4 Geary Cut retaining walls must rise full-height to upper frontage (>=36.5 m), got {min_top:.2}");
        }

        // Verify zero Layer::Verge spikes remain inside the Geary trench corridor.
        let tm = js.tile_mesh(center_key);
        let mut verge_in_trench = 0usize;
        for (ti, tri) in tm.indices.chunks_exact(3).enumerate() {
            if tm.layers[ti] != eo_street::Layer::Verge { continue; }
            let p0 = tm.positions[tri[0] as usize];
            let p1 = tm.positions[tri[1] as usize];
            let p2 = tm.positions[tri[2] as usize];
            let cx = (p0[0] + p1[0] + p2[0]) as f64 / 3.0;
            let cz = (p0[2] + p1[2] + p2[2]) as f64 / 3.0;
            if (-1280.0..=-1100.0).contains(&cx) && (-735.0..=-675.0).contains(&cz) {
                let z_center = -704.5 + (cx + 1191.0) * (-0.158);
                if (cz - z_center).abs() < 16.0 {
                    verge_in_trench += 1;
                }
            }
        }
        assert_eq!(verge_in_trench, 0, "Geary trench must have zero Layer::Verge spikes");

        // Verify Fillmore Bridge 254466689 exposes its unified 13.80 m concrete deck (`half = 6.90 m`,
        // `u_offset = -0.50 m` -> `lx ∈ [-7.40, +6.40]`, `lz ∈ [-12.80, +12.80]`), `#92918a` RGB +
        // `CONCRETE_DECK_PAVING_ALPHA = 252`, flush steel expansion joints at `±12.80 m`, bridge markings,
        // and `12×` L2 recessed soffit ceiling luminaires across Geary EB + WB bores.
        let (y_s, h_s) = w.deck_surface_at("254466689", -1188.4, -687.5).expect("Fillmore south deck_surface_at");
        let (y_n_w, h_n) = w.deck_surface_at("254466689", -1196.7, -720.8).expect("Fillmore north-west deck_surface_at");
        let (y_n_e, _) = w.deck_surface_at("254466689", -1190.7, -721.8).expect("Fillmore north-east deck_surface_at");
        assert!((h_s - 6.90).abs() < 0.05 && (h_n - 6.90).abs() < 0.05, "Fillmore Bridge unified half-width must be ~6.90 m, got {h_s:.3}/{h_n:.3}");
        assert!((f_sw.u_offset + 0.50).abs() < 0.02 && f_sw.concrete_deck, "Fillmore Bridge sweep must set u_offset=-0.50 and concrete_deck=true");
        let (s_c0, s_c1) = crate::fillmore_bridge::concrete_span(fillmore.length());
        assert!(((s_c1 - s_c0) - 25.60).abs() < 0.05, "Fillmore concrete deck span must be 25.60 m (z=±12.80 joints), got {:.2}", s_c1 - s_c0);
        assert!(y_s > 36.2 && y_n_w > y_n_e + 0.08, "Fillmore Bridge north crown must preserve W>E cross-slope ({y_n_w:.3} vs {y_n_e:.3})");

        let geary_lights: usize = w
            .all_tunnel_lights()
            .into_iter()
            .filter(|l| l.chain == geary_eb.id || l.chain == geary_wb.id)
            .count();
        assert_eq!(geary_lights, 12, "Geary EB+WB underpass bores must carry 12× L2 recessed soffit lights (6 per bore)");

        // Inspect rendered StructureMesh around Fillmore Bridge for concrete deck alpha 252 (`#92918a`
        // over `|lz| <= 12.80 m`), flush dark-charcoal asphalt transitions (`#3a3e44` over `|lz| > 12.80 m`),
        // flush expansion joints (`StructureClass::Joint`) at `lz = ±12.80 m`, and bridge markings.
        let mut concrete_deck_verts = 0usize;
        let mut asphalt_mouth_verts = 0usize;
        let mut south_joint_verts = 0usize;
        let mut north_joint_verts = 0usize;
        let mut bridge_paint_verts = 0usize;
        let f_orig = [-1191.05_f64, -704.40];
        let f_span = 5.3_f64.hypot(33.8);
        let f_az = [5.3 / f_span, 33.8 / f_span];
        for dz in -1..=1 {
            for dx in -1..=1 {
                let Some(sm) = w.render_tile_shared((center_key.0 + dx, center_key.1 + dz), 0) else { continue };
                for i in 0..sm.positions.len() {
                    let p = sm.positions[i];
                    if !((-1205.0..=-1175.0).contains(&(p[0] as f64)) && (-725.0..=-685.0).contains(&(p[2] as f64)) && p[1] > 35.5) {
                        continue;
                    }
                    let lz = (p[0] as f64 - f_orig[0]) * f_az[0] + (p[2] as f64 - f_orig[1]) * f_az[1];
                    let cls = sm.classes[i];
                    let col = sm.colors[i];
                    let rgb = [(col & 0xff) as u8, ((col >> 8) & 0xff) as u8, ((col >> 16) & 0xff) as u8];
                    let alpha = (col >> 24) as u8;
                    if cls == crate::StructureClass::DeckSurface as u8
                        && alpha == crate::CONCRETE_DECK_PAVING_ALPHA
                        && rgb == [126, 128, 127]
                    {
                        assert!(lz.abs() <= 12.85, "Concrete bridge deck vertex must stay within lz=±12.80 m, got lz={lz:.2}");
                        concrete_deck_verts += 1;
                    } else if cls == crate::StructureClass::DeckSurface as u8
                        && alpha == 255
                        && rgb == [58, 62, 68]
                        && lz.abs() >= 12.75
                    {
                        asphalt_mouth_verts += 1;
                    } else if cls == crate::StructureClass::Joint as u8 {
                        if (lz - 12.80).abs() <= 0.20 {
                            south_joint_verts += 1;
                        } else if (lz + 12.80).abs() <= 0.20 {
                            north_joint_verts += 1;
                        }
                    } else if cls == crate::StructureClass::Paint as u8 {
                        bridge_paint_verts += 1;
                    }
                }
            }
        }
        assert!(concrete_deck_verts >= 20, "Fillmore concrete deck must tag DeckSurface with #92918a + alpha 252");
        assert!(asphalt_mouth_verts >= 10, "Fillmore North/South mouths must carry flush #3a3e44 asphalt_04 transitions");
        assert!(south_joint_verts >= 6 && north_joint_verts >= 6, "Fillmore concrete deck must emit flush transverse steel expansion joints at BOTH z=+12.80 (got {south_joint_verts}) and z=-12.80 (got {north_joint_verts})");
        assert!(bridge_paint_verts >= 80, "Fillmore concrete deck must emit yellow hatched median, bus lines, and BUS ONLY stencils");

        // Verify portal floor skirts seal the full `TerrainCut` opening (14.5 m past portals on West & East).
        for &(x, z) in &[(-1214.0, -701.5), (-1212.0, -703.0), (-1168.0, -708.0), (-1166.0, -706.5)] {
            assert!(!probe_struct_ys(x, z).is_empty(), "extended portal cut ({x:.1},{z:.1}) must be sealed (zero black pit)");
        }

        // Verify kerbless median `Skirt` walls stay tucked below asphalt grade (never protrude a flush concrete rim).
        for wall in &w.tiles.walls {
            if wall.kind == crate::walls::Kind::Skirt
                && wall.secs.first().is_some_and(|s0| (-1260.0..=-1120.0).contains(&s0.p[0]) && (-730.0..=-685.0).contains(&s0.p[1]))
            {
                assert!(
                    wall.secs.iter().all(|s| s.top <= s.edge - 0.03),
                    "kerbless median Skirt walls must sit tucked below asphalt grade (no protruding concrete rim)"
                );
            }
        }

        // Verify portal floor skirts stay strictly below curved approach carriageway asphalt
        // on all 4 portal mouths (never poking upward through sag curves) while sealing the
        // extended `TerrainCut` opening, and verify zero 8 m terrain carpet bulge pokes through
        // the West WB North retaining wall (lx = -74..-68, lz = -9.0..-8.2).
        for (name, ch) in [("EB 398846303", geary_eb), ("WB 398846302", geary_wb)] {
            let sw = w.tiles.sweeps[ch.id as usize].as_ref().unwrap();
            for (lbl, st, out_t) in [("start", sw.st.first().unwrap(), -1.0_f64), ("end", sw.st.last().unwrap(), 1.0_f64)] {
                for d in [3.0_f64, 7.0, 11.0] {
                    let px = st.x + st.tx * out_t * d;
                    let pz = st.z + st.tz * out_t * d;
                    let ys = probe_struct_ys(px, pz);
                    assert!(!ys.is_empty(), "{name} {lbl} d={d:.0} ({px:.1},{pz:.1}) must be sealed");
                    let sy = js.surface_at(px, pz, None);
                    let max_y = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    assert!(
                        max_y <= sy - 0.04,
                        "{name} {lbl} d={d:.0} portal floor apron must stay strictly under road ({sy:.2}), got {max_y:.2}"
                    );
                }
            }
        }
        {
            let s_end = [-1188.4_f64, -687.5];
            let n_end = [-1193.7_f64, -721.3];
            let origin = [0.5 * (s_end[0] + n_end[0]), 0.5 * (s_end[1] + n_end[1])];
            let dz_v = [s_end[0] - n_end[0], s_end[1] - n_end[1]];
            let span = dz_v[0].hypot(dz_v[1]);
            let az = [dz_v[0] / span, dz_v[1] / span];
            let ax = [az[1], -az[0]];
            for lx in [-74.0_f64, -71.0, -68.0] {
                for lz in [-9.0_f64, -8.2] {
                    let wx = origin[0] + ax[0] * lx + az[0] * lz;
                    let wz = origin[1] + ax[1] * lx + az[1] * lz;
                    let cy = js.carpet_y(wx, wz);
                    let sy = js.surface_at(wx, wz, None);
                    assert!(
                        cy <= sy + 0.02,
                        "8 m terrain carpet must not bulge above West WB Geary trench at lx={lx:.0}, lz={lz:.1} (carpet={cy:.2}, surf={sy:.2})"
                    );
                }
            }
            // Verify zero walkless-corner phantom sidewalk or curb-wall triangles intrude across
            // the unified 13.80 m South or North Fillmore Bridge roadway mouths (`lx ∈ [-7.35, +6.35]`).
            let mut mouth_blockers = 0usize;
            let mut dark_brick_w = 0usize;
            let mut dark_brick_e = 0usize;
            let mut red_bus_verts = 0usize;
            let mut ada_ramp_tris = 0usize;
            let mut crosswalk_tris = 0usize;
            let mut colored_curb_verts = 0usize;
            assert_eq!(tm.semantics.len(), tm.positions.len(), "Fillmore-Geary corridor tile must carry per-vertex VertexSemantics");
            for (ti, tri) in tm.indices.chunks_exact(3).enumerate() {
                let layer = tm.layers[ti];
                let pts = [tm.positions[tri[0] as usize], tm.positions[tri[1] as usize], tm.positions[tri[2] as usize]];
                let cx_t = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
                let cy_t = (pts[0][1] + pts[1][1] + pts[2][1]) as f64 / 3.0;
                let cz_t = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
                let dx = cx_t - origin[0];
                let dz = cz_t - origin[1];
                let lx = dx * ax[0] + dz * ax[1];
                let lz = dx * az[0] + dz * az[1];
                if matches!(
                    layer,
                    eo_street::Layer::Sidewalk | eo_street::Layer::CurbTop | eo_street::Layer::CurbFace | eo_street::Layer::Ramp
                ) && (-7.35..=6.35).contains(&lx)
                    && ((12.85..=15.5).contains(&lz) || (-15.5..=-12.85).contains(&lz))
                    && cy_t > 35.0
                {
                    mouth_blockers += 1;
                }
                let sem0 = tm.semantics[tri[0] as usize];
                if layer == eo_street::Layer::Sidewalk
                    && (sem0.flags & eo_streetscape::sem_flags::DARK_PAVER) != 0
                    && sem0.material_id == (0x80 | (eo_streetscape::paving_material::PavingMaterial::BrickRunningBond as u8))
                {
                    if (-12.25..=-7.40).contains(&lx) && lz.abs() <= 12.85 {
                        dark_brick_w += 1;
                    } else if (6.40..=11.25).contains(&lx) && lz.abs() <= 12.85 {
                        dark_brick_e += 1;
                    }
                }
                if layer == eo_street::Layer::Ramp && (sem0.flags & eo_streetscape::sem_flags::TACTILE_DOME) != 0 {
                    ada_ramp_tris += 1;
                }
                if layer == eo_street::Layer::Marking && (sem0.flags & eo_streetscape::sem_flags::CROSSWALK) != 0 {
                    crosswalk_tris += 1;
                }
            }
            for i in 0..tm.positions.len() {
                let col = tm.colors[i];
                let rgb = [(col & 0xff) as u8, ((col >> 8) & 0xff) as u8, ((col >> 16) & 0xff) as u8];
                if rgb == [168, 68, 62] {
                    red_bus_verts += 1;
                }
                if (tm.semantics[i].flags & eo_streetscape::sem_flags::CURB_COLOR_MASK) != 0 {
                    colored_curb_verts += 1;
                }
            }
            assert_eq!(
                mouth_blockers, 0,
                "Fillmore Bridge North & South unified 13.80 m roadway mouths must have zero phantom sidewalk or curb-wall triangles"
            );
            assert!(dark_brick_w >= 16 && dark_brick_e >= 16, "Fillmore Bridge must emit dark running-bond brick sidewalks on both sides (W={dark_brick_w}, E={dark_brick_e})");
            assert!(red_bus_verts >= 40, "Geary Rapid terracotta-red bus lanes must be emitted in corridor tile");
            assert!(ada_ramp_tris >= 8, "Fillmore×Geary aligned flush yellow bridge-head ADA curb ramps must be emitted (got {ada_ramp_tris})");
            assert!(crosswalk_tris >= 40, "Fillmore×Geary aligned white continental crosswalks must be emitted");
            assert!(colored_curb_verts >= 20, "SFMTA colored curbs (sem_flags bits 13..=15) must be encoded");

            // Verify NE Geary WB frontage (`84733312`) widened to 2 lanes (~6.10 m) and strictly ZERO
            // kerb parking stalls exist on North Geary Rapid bus lane (`254466692`/`84733312`),
            // Fillmore Bridge (`254466689`), or sunken Geary trench runs.
            let mut ne_geary_widened = false;
            let mut total_corridor_stalls = 0usize;
            for (ei, e) in js.plan.entries.iter().enumerate() {
                let seg = &js.city.segments[e.road];
                if seg.street_id.as_deref() == Some("sf-street-84733312") {
                    assert!(e.half >= 3.00, "NE Geary 84733312 must be widened to 2 lanes (half >= 3.0 m), got {:.2}", e.half);
                    ne_geary_widened = true;
                }
                let st_cnt = js.kerb_stalls.get(ei).map_or(0, |s| s[0].len() + s[1].len());
                total_corridor_stalls += st_cnt;
                if matches!(
                    seg.street_id.as_deref(),
                    Some("sf-street-254466692" | "sf-street-84733312" | "sf-street-254466689" | "sf-street-398846302" | "sf-street-398846303" | "sf-street-8919251" | "sf-street-84733273")
                ) {
                    assert_eq!(st_cnt, 0, "Forbidden bus-lane/bridge/trench segment {:?} must have zero parking stalls", seg.street_id);
                }
            }
            assert!(ne_geary_widened, "NE Geary frontage 84733312 must be present and widened");
            assert!(total_corridor_stalls > 0, "Corridor metered curbs outside bus lane/trench must carry native kerb stalls");
        }

        // Verify `--no-fillmore-geary-detail` kill switch restores exact prior 3.05 m Fillmore Bridge output.
        crate::set_fillmore_geary_detail_local(Some(false));
        let mut o_off = streets.o.clone();
        o_off.fillmore_geary_detail = false;
        let c_sc = &streets.city;
        let sc_off = eo_street::StreetCity {
            segments: c_sc.segments.clone(),
            intersections: c_sc.intersections.clone(),
            crossings: c_sc.crossings.clone(),
            crossing_nodes: c_sc.crossing_nodes.clone(),
            continental: c_sc.continental.clone(),
        };
        let plan_off = eo_street::plan::build_plan(&sc_off, &o_off);
        let streets_off = eo_street::StreetWorld::from_plan(
            o_off,
            sc_off,
            plan_off,
            streets.terrain.clone(),
            eo_street::BuildingIndex::new(streets.buildings.rings.clone()),
        );
        let joined_off = crate::build_joined(&streets_off, &city, &ca, eo_landmarks::LandmarksJs::get(), opts).expect("build_joined off");
        let (_, h_off) = joined_off
            .structures
            .deck_surface_at("254466689", -1188.4, -687.5)
            .expect("Fillmore off deck_surface_at");
        assert!((h_off - 3.05).abs() < 0.05, "--no-fillmore-geary-detail must restore 3.05 m Fillmore Bridge half-width, got {h_off:.3}");
        let tm_off = joined_off.streets.as_ref().expect("streets off").tile_mesh(center_key);
        assert!(
            tm_off.semantics.iter().all(|s| (s.flags & eo_streetscape::sem_flags::DARK_PAVER) == 0),
            "--no-fillmore-geary-detail must not emit Fillmore dark-brick pavers"
        );

        crate::set_fillmore_geary_detail_local(None);
        crate::set_underpass_bridge_fix_local(None);
    }

    #[test]
    fn synthetic_bridge_over_twin_underpass_and_kill_switch() {
        let _lock = SWITCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = FixGuard;
        use crate::synthetic::{case, seg, solve, standards};
        let mut segs = vec![];
        // Fillmore-like N-S bridge (40 m) spanning twin E-W underpass bores (26 m) separated by 13 m.
        segs.push(seg("br", 0, "tertiary", 6.1, 5.0, &[[0.0, 20.0], [0.0, -20.0]], true));
        segs.push(seg("br-s", 0, "tertiary", 6.1, 5.0, &[[0.0, 60.0], [0.0, 20.0]], false));
        segs.push(seg("br-n", 0, "tertiary", 6.1, 5.0, &[[0.0, -20.0], [0.0, -60.0]], false));
        // Twin E-W underpass bores at z = +6.5 (EB) and z = -6.5 (WB), 26 m long, with street approaches.
        segs.push(seg("eb", 0, "primary", 9.15, 0.0, &[[-13.0, 6.5], [13.0, 6.5]], true));
        segs.push(seg("eb-w", 0, "primary", 6.1, 0.0, &[[-60.0, 6.5], [-13.0, 6.5]], false));
        segs.push(seg("eb-e", 0, "primary", 6.1, 0.0, &[[13.0, 6.5], [60.0, 6.5]], false));
        segs.push(seg("wb", 0, "primary", 6.1, 0.0, &[[13.0, -6.5], [-13.0, -6.5]], true));
        segs.push(seg("wb-e", 0, "primary", 6.1, 0.0, &[[60.0, -6.5], [13.0, -6.5]], false));
        segs.push(seg("wb-w", 0, "primary", 6.1, 0.0, &[[-13.0, -6.5], [-60.0, -6.5]], false));
        let ground = |_x: f64, z: f64| -> f64 {
            if z.abs() <= 12.5 {
                32.0
            } else {
                38.0
            }
        };
        let roads = [("br", 1, true, false), ("eb", 0, false, true), ("wb", 0, false, true)];
        let opts = crate::StructureOptions { tunnels: true, ..crate::StructureOptions::default() };

        // Run with fix ON.
        crate::set_underpass_bridge_fix_local(Some(true));
        let c_on = case(segs.clone(), &roads, &ground);
        let mut w_on = solve(&c_on, vec![], opts);
        let ca = standards();
        let lane = ca.metric("travel-lane-width-state-highway-min").unwrap();
        w_on.attach_meshes(&c_on.streets, &ca, &|_| lane).unwrap();

        let br_on = w_on.chains().iter().find(|c| c.pieces.iter().any(|p| p.way == "br")).unwrap();
        let eb_on = w_on.chains().iter().find(|c| c.pieces.iter().any(|p| p.way == "eb")).unwrap();
        let wb_on = w_on.chains().iter().find(|c| c.pieces.iter().any(|p| p.way == "wb")).unwrap();
        assert!(br_on.is_built() && eb_on.is_built() && wb_on.is_built());
        let br_sw = w_on.tiles.sweeps[br_on.id as usize].as_ref().unwrap();
        assert!(br_sw.st.iter().any(|s| !s.fill), "bridge over underpass must keep open soffit (fill=false)");
        assert!(br_sw.st.iter().all(|s| s.barrier == [false, false]), "urban sidewalk bridge must suppress Type 60 highway barriers");
        assert!(br_sw.st[br_sw.st.len() / 2].depth <= 0.60, "bridge slab depth over underpass should be shallow rigid-frame");
        let eb_sw = w_on.tiles.sweeps[eb_on.id as usize].as_ref().unwrap();
        let eb_ti = eb_sw.tunnel.as_ref().unwrap();
        assert!(eb_ti.plaza_soffit.is_some(), "shallow underpass under bridge must enter flat concrete box regime");
        let cov_len = eb_sw.st.iter().zip(&eb_ti.covered).filter(|&(_, &c)| c).map(|(s, _)| s.s);
        let cov_span = cov_len.clone().fold(f64::NEG_INFINITY, f64::max) - cov_len.fold(f64::INFINITY, f64::min);
        assert!(cov_span >= 14.0, "covered stretch must span bridge footprint, not shrink to 1.7m: {cov_span:.2}");
        assert!(eb_ti.twin[eb_sw.st.len() / 2][1], "twin bores 13m apart must unite across center median");
        let roof_top = eb_ti.plaza_soffit.unwrap() + roof_thick(eb_on, eb_ti);
        let br_mid_y = br_on.y_at(br_on.length() * 0.5);
        assert!(roof_top <= br_mid_y - 0.05, "underpass roof {roof_top:.3} must stay below bridge deck {br_mid_y:.3}");
        assert!(w_on.audit_tunnel_headroom(3.66, 2.44).iter().all(|a| a.clears_vehicle));

        // Run with kill switch OFF (`--no-underpass-bridge-fix`): restores legacy behavior.
        crate::set_underpass_bridge_fix_local(Some(false));
        let c_off = case(segs, &roads, &ground);
        let mut w_off = solve(&c_off, vec![], opts);
        w_off.attach_meshes(&c_off.streets, &ca, &|_| lane).unwrap();
        let br_off = w_off.chains().iter().find(|c| c.pieces.iter().any(|p| p.way == "br")).unwrap();
        let br_off_sw = w_off.tiles.sweeps[br_off.id as usize].as_ref().unwrap();
        assert!(br_off_sw.st.iter().all(|s| s.barrier == [true, true]), "kill-switch OFF must restore legacy deck barriers");
        let eb_off = w_off.chains().iter().find(|c| c.pieces.iter().any(|p| p.way == "eb")).unwrap();
        let eb_off_ti = w_off.tiles.sweeps[eb_off.id as usize].as_ref().unwrap().tunnel.as_ref().unwrap();
        assert!(eb_off_ti.plaza_soffit.is_none(), "kill-switch OFF must restore legacy non-box tunnel info");

        crate::set_underpass_bridge_fix_local(None);
    }
}
