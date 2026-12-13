//! S2 Parametric Cross-Sections & Ruled Tapers.
//!
//! Builds an ordered strip stack from centerline outward (Left and Right) strictly
//! from Survey > OSM tags > `Rulebook` — ZERO street-dimension literals in Rust!
//! Mirrors lane order, travel directions, turn pockets, shoulders, and parking
//! polarity automatically via `rulebook.driving_side()` (`DrivingSide::Right` vs `Left`).

use crate::ingest::{ParkingSideHint, SourceOneway, TaperHintKind};
use crate::network::{CleanedNetwork, Corridor, LevelKind};
use anyhow::Result;
use eo_data::standards::{DrivingSide, Rulebook};
use serde::{Deserialize, Serialize};

/// Canonical strip kind (matches `StreetContract` & `eo-render` layout semantics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StripKind {
    Median,
    Travel,
    TurnOnly,
    BusOnly,
    BikeOnly,
    BikeBuffer,
    Parking,
    EmergencyShoulder,
    Gutter,
    Kerb,
    EdgeZone,
    FurnishingPlanting,
    SidewalkThroughway,
    Frontage,
    Verge,
    Ditch,
    Barrier,
    SharedStreet,
    /// Explicit narrow single-lane bidirectional yield street/alley (`>= 2.03 m` sedan envelope).
    SharedYield,
    Alley,
    Ramp,
    BridgeDeck,
    TunnelBore,
    Stairway,
}

impl StripKind {
    pub fn is_carriageway(self) -> bool {
        matches!(
            self,
            StripKind::Median
                | StripKind::Travel
                | StripKind::TurnOnly
                | StripKind::BusOnly
                | StripKind::BikeOnly
                | StripKind::BikeBuffer
                | StripKind::Parking
                | StripKind::EmergencyShoulder
                | StripKind::Gutter
                | StripKind::SharedStreet
                | StripKind::SharedYield
                | StripKind::Alley
                | StripKind::Ramp
                | StripKind::BridgeDeck
                | StripKind::TunnelBore
        )
    }

    pub fn is_drivable_motor_lane(self) -> bool {
        matches!(
            self,
            StripKind::Travel
                | StripKind::TurnOnly
                | StripKind::BusOnly
                | StripKind::SharedStreet
                | StripKind::SharedYield
                | StripKind::Alley
                | StripKind::Ramp
                | StripKind::BridgeDeck
                | StripKind::TunnelBore
        )
    }

    pub fn is_sidewalk_zone(self) -> bool {
        matches!(
            self,
            StripKind::EdgeZone
                | StripKind::FurnishingPlanting
                | StripKind::SidewalkThroughway
                | StripKind::Frontage
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LaneRole {
    ThroughOnly,
    LeftTurnOnly,
    RightTurnOnly,
    ThroughLeft,
    ThroughRight,
    AllMovements,
    BusOnly,
    BikeOnly,
    EmergencyShoulder,
}

/// One ordered strip inside a corridor cross-section.
/// Lateral coordinates `u_lo..u_hi` are signed along `right_normal` (`-` left, `+` right).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StripSpec {
    pub ordinal: u16,
    pub kind: StripKind,
    pub role: Option<LaneRole>,
    /// Travel direction: +1 along corridor point order, -1 against, 0 non-directional/both.
    pub direction: i8,
    pub u_lo: f64,
    pub u_hi: f64,
    pub parking_hint: ParkingSideHint,
}

impl StripSpec {
    /// The same strip keeps its seed when the surface is split at a tile boundary.
    pub fn wear_seed(&self, corridor_id: u64) -> u32 {
        corridor_id as u32 ^ (self.ordinal as u32).wrapping_mul(0x9e3779b9)
    }

    pub fn width(&self) -> f64 {
        (self.u_hi - self.u_lo).abs()
    }
    pub fn center_u(&self) -> f64 {
        0.5 * (self.u_lo + self.u_hi)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaperKind {
    Split1To2,
    Drop2To1,
    TurnPocket,
    WidthChange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MergePriority {
    ZipperAlternate,
    LeftYields,
    RightYields,
}

/// Ruled longitudinal width taper along a corridor (`s_start..s_end`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaperSpan {
    pub kind: TaperKind,
    pub s_start: f64,
    pub s_end: f64,
    /// Extra half-width added on the left side (`-u`) at full expansion.
    pub delta_left_m: f64,
    /// Extra half-width added on the right side (`+u`) at full expansion.
    pub delta_right_m: f64,
    /// True if expanding (`0 -> delta`) as `s` increases; false if narrowing (`delta -> 0`).
    pub expanding: bool,
    pub pocket_role: Option<LaneRole>,
    pub merge_priority: MergePriority,
}

impl TaperSpan {
    /// Smooth cosine-eased factor in `[0, 1]` at station `s`.
    pub fn factor_at(&self, s: f64) -> f64 {
        let span = (self.s_end - self.s_start).max(1e-6);
        let t = ((s - self.s_start) / span).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        if self.expanding { smooth } else { 1.0 - smooth }
    }
}

/// Full S2 parametric cross-section of one corridor.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorridorSection {
    pub corridor_idx: usize,
    pub corridor_id: u64,
    pub driving_side: DrivingSide,
    pub strips: Vec<StripSpec>,
    /// Carriageway outer edges (`[-half_left, +half_right]`) including gutter, excluding kerb.
    pub carriage_left_m: f64,
    pub carriage_right_m: f64,
    /// Kerb top outer width on each side (`0.0` for kerb-free / rural roads).
    pub kerb_width_left_m: f64,
    pub kerb_width_right_m: f64,
    /// Total sidewalk width (edge + furnishing + throughway + frontage) outside kerb.
    pub walk_left_m: f64,
    pub walk_right_m: f64,
    /// Outer verge + ditch reach for kerb-free rural roads.
    pub verge_left_m: f64,
    pub verge_right_m: f64,
    pub has_kerb: bool,
    pub speed_limit_mps: f64,
    pub tapers: Vec<TaperSpan>,
}

impl CorridorSection {
    pub fn carriageway_half_left_at(&self, s: f64) -> f64 {
        let mut h = self.carriage_left_m;
        for t in &self.tapers {
            h += t.delta_left_m * t.factor_at(s);
        }
        h
    }

    pub fn carriageway_half_right_at(&self, s: f64) -> f64 {
        let mut h = self.carriage_right_m;
        for t in &self.tapers {
            h += t.delta_right_m * t.factor_at(s);
        }
        h
    }

    pub fn total_half_left_at(&self, s: f64) -> f64 {
        self.carriageway_half_left_at(s) + self.kerb_width_left_m + self.walk_left_m + self.verge_left_m
    }

    pub fn total_half_right_at(&self, s: f64) -> f64 {
        self.carriageway_half_right_at(s) + self.kerb_width_right_m + self.walk_right_m + self.verge_right_m
    }

    /// Maximum carriageway half-width (used by S3 junction setback calculations).
    pub fn max_carriage_half(&self) -> f64 {
        let dl: f64 = self.tapers.iter().map(|t| t.delta_left_m).sum();
        let dr: f64 = self.tapers.iter().map(|t| t.delta_right_m).sum();
        (self.carriage_left_m + dl).max(self.carriage_right_m + dr)
    }

    /// Re-pack surviving strips cleanly edge-to-edge without gaps and refresh
    /// `carriage_left_m`, `carriage_right_m`, `verge_*`, and `walk_*` extents.
    pub fn repack_strips(&mut self) {
        let mut carr_left: Vec<StripSpec> = Vec::new();
        let mut carr_center: Vec<StripSpec> = Vec::new();
        let mut carr_right: Vec<StripSpec> = Vec::new();
        let mut outer_left: Vec<StripSpec> = Vec::new();
        let mut outer_right: Vec<StripSpec> = Vec::new();

        for s in self.strips.drain(..) {
            if s.kind.is_carriageway() {
                if s.u_lo < -1e-6 && s.u_hi > 1e-6 {
                    carr_center.push(s);
                } else if s.center_u() < 0.0 {
                    carr_left.push(s);
                } else {
                    carr_right.push(s);
                }
            } else if s.center_u() < 0.0 {
                outer_left.push(s);
            } else {
                outer_right.push(s);
            }
        }

        // Sort inner-to-outer on each side.
        carr_left.sort_by(|a, b| b.u_hi.total_cmp(&a.u_hi));
        carr_right.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo));
        outer_left.sort_by(|a, b| b.u_hi.total_cmp(&a.u_hi));
        outer_right.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo));

        let mut packed = Vec::new();
        // Pack ALL carriageway strips cleanly edge-to-edge centered symmetrically on u = 0
        // (matching surveyed curb-to-curb road centerlines so curbs sit at ±0.5 * total_w
        // while preserving exact strip ordering and opposing-lane divider offset!).
        let mut all_c: Vec<StripSpec> = carr_left
            .into_iter()
            .rev()
            .chain(carr_center)
            .chain(carr_right)
            .collect();
        let total_w: f64 = all_c.iter().map(|s| s.width()).sum();
        let mut u = -0.5 * total_w;
        for s in &mut all_c {
            let w = s.width();
            s.u_lo = u;
            s.u_hi = u + w;
            u += w;
        }
        packed.extend(all_c);
        let cur_l = -0.5 * total_w;
        let cur_r = 0.5 * total_w;

        self.carriage_left_m = (-cur_l).max(0.0);
        self.carriage_right_m = cur_r.max(0.0);

        let mut ol = cur_l;
        let mut kerb_l = 0.0;
        let mut walk_l = 0.0;
        let mut verge_l = 0.0;
        for mut s in outer_left {
            let w = s.width();
            s.u_hi = ol;
            s.u_lo = ol - w;
            ol -= w;
            match s.kind {
                StripKind::Kerb | StripKind::Barrier => kerb_l += w,
                k if k.is_sidewalk_zone() => walk_l += w,
                StripKind::Verge | StripKind::Ditch => verge_l += w,
                _ => {}
            }
            packed.push(s);
        }
        let mut or = cur_r;
        let mut kerb_r = 0.0;
        let mut walk_r = 0.0;
        let mut verge_r = 0.0;
        for mut s in outer_right {
            let w = s.width();
            s.u_lo = or;
            s.u_hi = or + w;
            or += w;
            match s.kind {
                StripKind::Kerb | StripKind::Barrier => kerb_r += w,
                k if k.is_sidewalk_zone() => walk_r += w,
                StripKind::Verge | StripKind::Ditch => verge_r += w,
                _ => {}
            }
            packed.push(s);
        }
        self.kerb_width_left_m = kerb_l;
        self.kerb_width_right_m = kerb_r;
        self.walk_left_m = walk_l;
        self.walk_right_m = walk_r;
        self.verge_left_m = verge_l;
        self.verge_right_m = verge_r;

        packed.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo));
        for (idx, s) in packed.iter_mut().enumerate() {
            s.ordinal = idx as u16;
        }
        self.strips = packed;
    }

    /// Rulebook-driven Shedding Ladder: fit this corridor's carriageway inside optional
    /// `(max_left_m, max_right_m)` budgets by dropping whole secondary strips in strict
    /// priority order — NEVER squashing any motor lane below vehicle minimum!
    ///
    /// Shedding order:
    /// 1. Verge / Ditch
    /// 2. Parking
    /// 3. BikeBuffer
    /// 4. Median
    /// 5. EmergencyShoulder
    /// 6. TurnOnly / tapers on constrained side
    /// 7. BikeOnly
    /// 8. Excess Travel/BusOnly/Ramp/Deck/Bore lanes (one whole lane at a time, keeping >= 1)
    /// 9. Gutter (only when down to 1 lane and still tight)
    /// 10. Explicit `StripKind::SharedYield` (`>= SEDAN_MIN_LANE_M = 2.03 m`, never narrower!)
    ///
    /// Returns `Ok(true)` if any strip/taper was shed.
    pub fn apply_shedding_ladder(
        &mut self,
        max_left_m: Option<f64>,
        max_right_m: Option<f64>,
        rb: &Rulebook,
    ) -> Result<bool> {
        let bus_min = rb.vehicle_width_max()?.max(crate::validate::BUS_MIN_LANE_M);
        let sedan_min = crate::validate::SEDAN_MIN_LANE_M;

        let exceeds = |sec: &Self| -> (bool, bool) {
            let dl: f64 = sec.tapers.iter().map(|t| t.delta_left_m).sum();
            let dr: f64 = sec.tapers.iter().map(|t| t.delta_right_m).sum();
            let over_l = max_left_m.is_some_and(|m| sec.carriage_left_m + dl > m + 0.02);
            let over_r = max_right_m.is_some_and(|m| sec.carriage_right_m + dr > m + 0.02);
            (over_l, over_r)
        };

        let mut changed = false;
        let (mut over_l, mut over_r) = exceeds(self);
        if !over_l && !over_r {
            return Ok(false);
        }

        // Drop tapers expanding into the constrained side(s) first.
        if !self.tapers.is_empty() {
            let before = self.tapers.len();
            self.tapers.retain(|t| {
                !(over_l && t.delta_left_m > 1e-4) && !(over_r && t.delta_right_m > 1e-4)
            });
            if self.tapers.len() != before {
                changed = true;
            }
        }

        // Priority shedding stages (whole strip removal only).
        // Before dropping a surveyed `BikeOnly` facility, first narrow drivable motor lanes
        // down to the rulebook urban minimum (`>= 3.05 m > bus_min`) or shed an excess motor
        // lane when `>= 3` lanes exist so Embarcadero / Polk St protected bikeways survive intact!
        let pre_bike_stages: &[&[StripKind]] = &[
            &[StripKind::Verge, StripKind::Ditch],
            &[StripKind::Parking],
            &[StripKind::BikeBuffer],
            &[StripKind::Median],
            &[StripKind::EmergencyShoulder],
            &[StripKind::TurnOnly],
        ];
        let urban_min_lane = rb.lane_width_urban()?.max(bus_min);

        for stage in pre_bike_stages {
            (over_l, over_r) = exceeds(self);
            if !over_l && !over_r {
                return Ok(changed);
            }
            // For `EmergencyShoulder`, smoothly trim the shoulder width to fit the available
            // budget (down to >= 0.20 m paved asphalt) instead of dropping the entire 3.05 m
            // shoulder all at once — prevents parallel freeway/toll-plaza approaches from
            // opening 1 m grass wedges between adjacent asphalt lanes!
            if *stage == [StripKind::EmergencyShoulder] {
                let dl: f64 = self.tapers.iter().map(|t| t.delta_left_m).sum();
                let dr: f64 = self.tapers.iter().map(|t| t.delta_right_m).sum();
                let ex_l = max_left_m.map_or(0.0, |m| (self.carriage_left_m + dl - m).max(0.0));
                let ex_r = max_right_m.map_or(0.0, |m| (self.carriage_right_m + dr - m).max(0.0));
                let need_total = 2.0 * ex_l.max(ex_r);
                if need_total > 0.02 {
                    let mut rem = need_total;
                    // Prefer trimming constrained side's shoulder first, then the opposite side.
                    for pass in 0..2 {
                        if rem <= 0.02 {
                            break;
                        }
                        let mut drop_idxs = Vec::new();
                        for (i, s) in self.strips.iter_mut().enumerate() {
                            if rem <= 0.02 || s.kind != StripKind::EmergencyShoulder {
                                continue;
                            }
                            let on_l = s.center_u() <= 0.0;
                            let on_r = s.center_u() >= 0.0;
                            if pass == 0 && !((over_l && on_l) || (over_r && on_r)) {
                                continue;
                            }
                            let w = s.width();
                            if w - rem >= 0.20 {
                                if on_l {
                                    s.u_lo += rem;
                                } else {
                                    s.u_hi -= rem;
                                }
                                rem = 0.0;
                                changed = true;
                            } else {
                                drop_idxs.push(i);
                                rem = (rem - w).max(0.0);
                                changed = true;
                            }
                        }
                        for i in drop_idxs.into_iter().rev() {
                            self.strips.remove(i);
                        }
                        if changed {
                            self.repack_strips();
                        }
                    }
                }
                continue;
            }
            // Prefer removing from the constrained side(s) first; fall back to either side
            // since symmetric repacking shrinks both sides for single-sided/median removals.
            let mut removed = false;
            for pass in 0..2 {
                let idx = self.strips.iter().enumerate().find_map(|(i, s)| {
                    if !stage.contains(&s.kind) {
                        return None;
                    }
                    let on_l = s.center_u() <= 0.0;
                    let on_r = s.center_u() >= 0.0;
                    if pass == 0 && !((over_l && on_l) || (over_r && on_r)) {
                        return None;
                    }
                    Some(i)
                });
                if let Some(i) = idx {
                    self.strips.remove(i);
                    self.repack_strips();
                    changed = true;
                    removed = true;
                    break;
                }
            }
            if removed {
                // Re-check this stage in case both sides carry e.g. Parking.
                (over_l, over_r) = exceeds(self);
                if over_l || over_r {
                    let idx2 = self.strips.iter().position(|s| stage.contains(&s.kind));
                    if let Some(i) = idx2 {
                        self.strips.remove(i);
                        self.repack_strips();
                        changed = true;
                    }
                }
            }
        }

        // Preserve surveyed bikeways: if narrowing motor lanes to `urban_min_lane` (still >= bus_min)
        // or shedding an excess motor lane (when >= 3 motor lanes exist) fits the budget, do that
        // before ever dropping `BikeOnly`!
        (over_l, over_r) = exceeds(self);
        if (over_l || over_r) && self.strips.iter().any(|s| s.kind == StripKind::BikeOnly) {
            let mut trimmed_any = false;
            for s in &mut self.strips {
                if s.kind.is_drivable_motor_lane() && s.width() > urban_min_lane + 0.05 {
                    let mid = s.center_u();
                    s.u_lo = mid - 0.5 * urban_min_lane;
                    s.u_hi = mid + 0.5 * urban_min_lane;
                    trimmed_any = true;
                }
            }
            if trimmed_any {
                self.repack_strips();
                changed = true;
            }
            loop {
                (over_l, over_r) = exceeds(self);
                if !over_l && !over_r {
                    return Ok(changed);
                }
                let motor_indices: Vec<usize> = self
                    .strips
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.kind.is_drivable_motor_lane())
                    .map(|(i, _)| i)
                    .collect();
                if motor_indices.len() <= 2 {
                    break;
                }
                let drop_idx = if over_r {
                    *motor_indices.last().unwrap()
                } else {
                    motor_indices[0]
                };
                self.strips.remove(drop_idx);
                self.repack_strips();
                changed = true;
            }
        }

        // Stage 7: Shed `BikeOnly` only if still over budget after conserving motor lanes.
        loop {
            (over_l, over_r) = exceeds(self);
            if !over_l && !over_r {
                return Ok(changed);
            }
            let Some(i) = self.strips.iter().position(|s| s.kind == StripKind::BikeOnly) else {
                break;
            };
            self.strips.remove(i);
            self.repack_strips();
            changed = true;
        }

        // Stage 8: Shed excess motor lanes ONE WHOLE LANE at a time (keep at least 1!).
        loop {
            (over_l, over_r) = exceeds(self);
            if !over_l && !over_r {
                return Ok(changed);
            }
            let motor_indices: Vec<usize> = self
                .strips
                .iter()
                .enumerate()
                .filter(|(_, s)| s.kind.is_drivable_motor_lane())
                .map(|(i, _)| i)
                .collect();
            if motor_indices.len() <= 1 {
                break;
            }
            // Remove outermost motor lane on the constrained side.
            let drop_idx = if over_r {
                *motor_indices.last().unwrap()
            } else {
                motor_indices[0]
            };
            self.strips.remove(drop_idx);
            self.repack_strips();
            changed = true;
        }

        // Stage 9: If 1 motor lane + gutters still exceed budget, shed gutters cleanly.
        (over_l, over_r) = exceeds(self);
        if over_l || over_r {
            let before = self.strips.len();
            self.strips.retain(|s| s.kind != StripKind::Gutter);
            if self.strips.len() != before {
                self.repack_strips();
                changed = true;
            }
        }

        // Stage 10: If a single motor lane still exceeds budget, trim it strictly to fit the
        // remaining budget (`>= SEDAN_MIN_LANE_M = 2.03 m`, never narrower!). Keep `Travel`
        // whenever `target_w >= bus_min`; only downgrade to explicit `SharedYield` when
        // `target_w < bus_min` (never crushing a 6 m budget down to 2.59 m!).
        (over_l, over_r) = exceeds(self);
        if over_l || over_r {
            let max_total = match (max_left_m, max_right_m) {
                (Some(l), Some(r)) => l + r,
                (Some(l), None) => l * 2.0,
                (None, Some(r)) => r * 2.0,
                (None, None) => bus_min,
            };
            let target_w = max_total.max(sedan_min);
            if let Some(m) = self.strips.iter_mut().find(|s| s.kind.is_drivable_motor_lane()) {
                let cur_w = m.width();
                if target_w < cur_w - 0.05 {
                    if target_w < bus_min {
                        m.kind = StripKind::SharedYield;
                        m.role = Some(LaneRole::AllMovements);
                        m.direction = 0;
                    }
                    m.u_lo = -0.5 * target_w;
                    m.u_hi = 0.5 * target_w;
                    self.repack_strips();
                    changed = true;
                }
            }
        }

        Ok(changed)
    }

    /// Expand ONLY the facing side (`right = true` -> `+u`, `right = false` -> `-u`) of a
    /// motorway's `EmergencyShoulder` by `extra_m` (capped at `max_shoulder_m` total paved
    /// shoulder on that side) WITHOUT shifting any `Travel` lane `[u_lo, u_hi]` or the
    /// opposite outer kerb edge. Used to weld narrow grass gaps between parallel same-direction
    /// toll-plaza / freeway lanes cleanly asphalt-to-asphalt.
    pub fn expand_motorway_shoulder_side(
        &mut self,
        right: bool,
        extra_m: f64,
        max_shoulder_m: f64,
    ) -> bool {
        if extra_m <= 0.02 || max_shoulder_m <= 0.0 {
            return false;
        }
        let mut sh_idx: Option<usize> = None;
        for (i, s) in self.strips.iter().enumerate() {
            if s.kind == StripKind::EmergencyShoulder {
                if right && s.center_u() >= 0.0 {
                    sh_idx = Some(i);
                } else if !right && s.center_u() <= 0.0 {
                    sh_idx = Some(i);
                }
            }
        }
        let cur_sh = sh_idx.map_or(0.0, |i| self.strips[i].width());
        let add = extra_m.min((max_shoulder_m - cur_sh).max(0.0));
        if add <= 0.02 {
            return false;
        }
        if right {
            if let Some(i) = sh_idx {
                self.strips[i].u_hi += add;
            } else {
                let u0 = self.carriage_right_m;
                let ord = self.strips.len() as u16;
                let dir = self.strips.iter().find(|s| s.direction != 0).map_or(1, |s| s.direction);
                self.strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::EmergencyShoulder,
                    role: Some(LaneRole::EmergencyShoulder),
                    direction: dir,
                    u_lo: u0,
                    u_hi: u0 + add,
                    parking_hint: ParkingSideHint::None,
                });
            }
            for s in &mut self.strips {
                if s.kind == StripKind::Barrier && s.center_u() >= 0.0 {
                    s.u_lo += add;
                    s.u_hi += add;
                }
            }
            self.carriage_right_m += add;
        } else {
            if let Some(i) = sh_idx {
                self.strips[i].u_lo -= add;
            } else {
                let u0 = -self.carriage_left_m;
                let ord = self.strips.len() as u16;
                let dir = self.strips.iter().find(|s| s.direction != 0).map_or(1, |s| s.direction);
                self.strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::EmergencyShoulder,
                    role: Some(LaneRole::EmergencyShoulder),
                    direction: dir,
                    u_lo: u0 - add,
                    u_hi: u0,
                    parking_hint: ParkingSideHint::None,
                });
            }
            for s in &mut self.strips {
                if s.kind == StripKind::Barrier && s.center_u() <= 0.0 {
                    s.u_lo -= add;
                    s.u_hi -= add;
                }
            }
            self.carriage_left_m += add;
        }
        self.strips
            .sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo).then(a.ordinal.cmp(&b.ordinal)));
        true
    }
}

fn lane_width_for_class(highway: &str, rb: &Rulebook) -> Result<f64> {
    match highway {
        "motorway" | "trunk" => rb.lane_width_highway(),
        "motorway_link" | "trunk_link" => rb.ramp_lane_width(),
        "primary" | "primary_link" | "secondary" | "secondary_link" => rb.lane_width_arterial(),
        _ => rb.lane_width_urban(),
    }
}

fn speed_for_corridor(c: &Corridor, rb: &Rulebook) -> Result<f64> {
    if let Some(v) = c.maxspeed_mps {
        if v.is_finite() && v > 1.0 {
            return Ok(v);
        }
    }
    match c.highway.as_str() {
        "motorway" | "trunk" => rb.speed_highway_mps(),
        _ => rb.speed_urban_mps(),
    }
}

fn is_barrier_freeway(c: &Corridor) -> bool {
    if !c.is_motorway_or_ramp() {
        return false;
    }
    // Urban surface `trunk` boulevards with surveyed pedestrian sidewalks (e.g. 19th Ave,
    // Van Ness Ave, Lombard St, Park Presidio Blvd) have real curbs and sidewalks rather
    // than concrete freeway barriers!
    let has_surveyed_walk = c.highway == "trunk"
        && c.level_id == 0
        && c.level_kind == LevelKind::Ground
        && (c.sidewalk_left_m.is_some_and(|v| v > 0.1) || c.sidewalk_right_m.is_some_and(|v| v > 0.1));
    !has_surveyed_walk
}

fn sidewalk_width_for_class(c: &Corridor, rb: &Rulebook) -> Result<f64> {
    if c.kerb_free || c.rural_verge_ditch || is_barrier_freeway(c) {
        return Ok(0.0);
    }
    match c.highway.as_str() {
        "trunk" | "primary" | "secondary" => rb.sidewalk_width_commercial(),
        "tertiary" | "residential" | "unclassified" => rb.sidewalk_width_residential(),
        "service" | "living_street" => rb.sidewalk_width_alley(),
        _ => rb.sidewalk_width_industrial(),
    }
}

/// Fit an ordinary curb-to-curb survey without spending bike, parking or gutter
/// width on rounding differences. Preserve the same lane floors as the shedding
/// ladder. When there is no feasible fit the ladder still has priority.
fn fit_carriageway(sec: &mut CorridorSection, target: f64, rb: &Rulebook) -> Result<bool> {
    let delta = target - (sec.carriage_left_m + sec.carriage_right_m);
    let bus_min = rb.vehicle_width_max()?.max(crate::validate::BUS_MIN_LANE_M);
    let weight = |s: &StripSpec| {
        if !s.kind.is_drivable_motor_lane() {
            return 0.0;
        }
        if delta >= 0.0 {
            return 1.0;
        }
        let floor = if s.kind == StripKind::SharedYield {
            crate::validate::SEDAN_MIN_LANE_M
        } else {
            bus_min
        };
        (s.width() - floor).max(0.0)
    };
    let total: f64 = sec.strips.iter().map(weight).sum();
    if total == 0.0 || delta < -total {
        return Ok(false);
    }
    // Pack in the existing lateral order. Expanding across the centre line
    // before repacking can otherwise swap a lane with the median.
    let mut u = -target * 0.5;
    for s in sec.strips.iter_mut().filter(|s| s.kind.is_carriageway()) {
        let width = s.width() + delta * weight(s) / total;
        s.u_lo = u;
        s.u_hi = u + width;
        u = s.u_hi;
    }
    sec.repack_strips();
    Ok(true)
}

/// Build S2 parametric cross-sections for every corridor in `net` using `rulebook`
/// (zero street-dimension literals in Rust; all values read via `Rulebook`).
pub fn build_sections(net: &CleanedNetwork, rb: &Rulebook) -> Result<Vec<CorridorSection>> {
    build_sections_with_frontages(net, rb, false)
}

pub(crate) fn build_sections_with_frontages(
    net: &CleanedNetwork,
    rb: &Rulebook,
    surveyed_frontages: bool,
) -> Result<Vec<CorridorSection>> {
    let side = rb.driving_side();
    let lane_parking_w = rb.parking_parallel_width()?;
    let bike_w = rb.bike_lane_width_min()?;
    let bike_sep_w = rb.bike_lane_separated_width()?;
    let bike_buf_w = rb.bike_lane_buffer_width()?;
    let gutter_w = rb.gutter_width()?;
    let curb_h = rb.curb_height()?;
    // Kerb top width matches standard curb face reveal (or barrier base width on decks).
    let barrier_w = rb.barrier_base_width()?;
    let edge_z = rb.sidewalk_edge_zone()?;
    let furn_z = rb.sidewalk_furnishing_min()?;
    let front_z = rb.sidewalk_frontage_min()?;
    let through_min = rb.sidewalk_throughway_min()?;
    let shoulder_r = rb.shoulder_right_width()?;
    let (ramp_sh_l, ramp_sh_r) = rb.ramp_shoulders()?;
    let turn_w = rb.turn_lane_width()?;
    let turn_taper_m = rb.taper_turn_bay_urban()?;
    let turn_storage_m = rb.turn_storage_min()?;
    let transit_w = rb.lane_width_transit()?;

    let mut sections = Vec::with_capacity(net.corridors.len());

    for (ci, c) in net.corridors.iter().enumerate() {
        let speed_mps = speed_for_corridor(c, rb)?;
        let mut strips: Vec<StripSpec> = Vec::new();
        let mut ord: u16 = 0;

        // Pedestrian-only stairway or standalone path.
        if c.is_pedestrian_only() {
            let half = rb.sidewalk_throughway_default()? * 0.5;
            let kind = if c.stairway { StripKind::Stairway } else { StripKind::SidewalkThroughway };
            strips.push(StripSpec {
                ordinal: 0,
                kind,
                role: None,
                direction: 0,
                u_lo: -half,
                u_hi: half,
                parking_hint: ParkingSideHint::None,
            });
            sections.push(CorridorSection {
                corridor_idx: ci,
                corridor_id: c.id,
                driving_side: side,
                strips,
                carriage_left_m: half,
                carriage_right_m: half,
                kerb_width_left_m: 0.0,
                kerb_width_right_m: 0.0,
                walk_left_m: 0.0,
                walk_right_m: 0.0,
                verge_left_m: 0.0,
                verge_right_m: 0.0,
                has_kerb: false,
                speed_limit_mps: rb.ped_walk_speed_mps()?,
                tapers: Vec::new(),
            });
            continue;
        }

        // Universal Z-style serpentine switchback corridor (`--switchback-streets`):
        // single centered narrow lane from `Rulebook` with crisp concentric curb rim and
        // ZERO wide folded sidewalks or parking lanes inside the Z-curves.
        if c.is_switchback {
            let sb_cfg = crate::switchback::SwitchbackDetectConfig::from_rulebook(rb)?;
            let half = 0.5 * sb_cfg.carriageway_width_m;
            let dir = match c.oneway {
                SourceOneway::Forward => 1i8,
                SourceOneway::Reverse => -1i8,
                SourceOneway::Both => 0i8,
            };
            strips.push(StripSpec {
                ordinal: 0,
                kind: StripKind::Kerb,
                role: None,
                direction: 0,
                u_lo: -(half + curb_h),
                u_hi: -half,
                parking_hint: ParkingSideHint::None,
            });
            strips.push(StripSpec {
                ordinal: 1,
                kind: StripKind::Travel,
                role: Some(LaneRole::AllMovements),
                direction: dir,
                u_lo: -half,
                u_hi: half,
                parking_hint: ParkingSideHint::None,
            });
            strips.push(StripSpec {
                ordinal: 2,
                kind: StripKind::Kerb,
                role: None,
                direction: 0,
                u_lo: half,
                u_hi: half + curb_h,
                parking_hint: ParkingSideHint::None,
            });
            sections.push(CorridorSection {
                corridor_idx: ci,
                corridor_id: c.id,
                driving_side: side,
                strips,
                carriage_left_m: half,
                carriage_right_m: half,
                kerb_width_left_m: curb_h,
                kerb_width_right_m: curb_h,
                walk_left_m: 0.0,
                walk_right_m: 0.0,
                verge_left_m: 0.0,
                verge_right_m: 0.0,
                has_kerb: true,
                speed_limit_mps: speed_mps,
                tapers: Vec::new(),
            });
            continue;
        }

        let lw = lane_width_for_class(&c.highway, rb)?;
        let (fwd_n, bwd_n) = match c.oneway {
            SourceOneway::Forward => (c.lanes.or(c.lanes_forward).unwrap_or(1).max(1), 0),
            SourceOneway::Reverse => (0, c.lanes.or(c.lanes_backward).unwrap_or(1).max(1)),
            SourceOneway::Both => {
                let total = c.lanes.unwrap_or(2).max(2);
                let f = c.lanes_forward.unwrap_or(total / 2).max(1);
                let b = c.lanes_backward.unwrap_or(total.saturating_sub(f)).max(1);
                (f, b)
            }
        };

        let travel_kind = match c.level_kind {
            LevelKind::BridgeDeck => StripKind::BridgeDeck,
            LevelKind::TunnelBore | LevelKind::CutAndCover => StripKind::TunnelBore,
            LevelKind::Ramp => StripKind::Ramp,
            LevelKind::Ground => {
                if c.shared_plaza {
                    StripKind::SharedStreet
                } else if c.highway == "service" {
                    StripKind::Alley
                } else {
                    StripKind::Travel
                }
            }
        };

        let median_w = c.divided_median_m.max(0.0);
        let mut cursor_r = median_w * 0.5;
        let mut cursor_l = -median_w * 0.5;

        if median_w > 0.05 {
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Median,
                role: None,
                direction: 0,
                u_lo: cursor_l,
                u_hi: cursor_r,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
        }

        // In RHT (+1): forward (+1) traffic uses right side (+u), backward (-1) uses left side (-u).
        // In LHT (-1): forward (+1) traffic uses left side (-u), backward (-1) uses right side (+u)!
        let (right_n, right_dir, left_n, left_dir) = match side {
            DrivingSide::Right => (fwd_n, 1i8, bwd_n, -1i8),
            DrivingSide::Left => (bwd_n, -1i8, fwd_n, 1i8),
        };

        // Handle one-way streets centered symmetrically around u=0.
        if c.oneway != SourceOneway::Both {
            let n_lanes = (fwd_n + bwd_n).max(1);
            let dir = if c.oneway == SourceOneway::Forward { 1i8 } else { -1i8 };
            let total_w = n_lanes as f64 * lw;
            let mut u = -total_w * 0.5;
            for k in 0..n_lanes {
                let is_curb_lane = match (side, dir) {
                    (DrivingSide::Right, 1) | (DrivingSide::Left, -1) => k + 1 == n_lanes,
                    _ => k == 0,
                };
                let (kind, role, w) = if c.bus_lane && is_curb_lane && n_lanes >= 2 {
                    (StripKind::BusOnly, LaneRole::BusOnly, transit_w)
                } else {
                    (travel_kind, LaneRole::AllMovements, lw)
                };
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role: Some(role),
                    direction: dir,
                    u_lo: u,
                    u_hi: u + w,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                u += w;
            }
            cursor_l = -total_w * 0.5;
            cursor_r = u;
        } else {
            // Two-way: build right-side (+u) lanes from median outward, then left-side (-u) outward.
            for k in 0..right_n {
                let is_outer = k + 1 == right_n;
                let (kind, role, w) = if c.bus_lane && is_outer && right_n >= 2 {
                    (StripKind::BusOnly, LaneRole::BusOnly, transit_w)
                } else if right_n >= 2 && k == 0 {
                    (travel_kind, LaneRole::ThroughLeft, lw)
                } else if right_n >= 2 && is_outer {
                    (travel_kind, LaneRole::ThroughRight, lw)
                } else {
                    (travel_kind, LaneRole::AllMovements, lw)
                };
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role: Some(role),
                    direction: right_dir,
                    u_lo: cursor_r,
                    u_hi: cursor_r + w,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                cursor_r += w;
            }
            for k in 0..left_n {
                let is_outer = k + 1 == left_n;
                let (kind, role, w) = if c.bus_lane && is_outer && left_n >= 2 {
                    (StripKind::BusOnly, LaneRole::BusOnly, transit_w)
                } else if left_n >= 2 && k == 0 {
                    (travel_kind, LaneRole::ThroughLeft, lw)
                } else if left_n >= 2 && is_outer {
                    (travel_kind, LaneRole::ThroughRight, lw)
                } else {
                    (travel_kind, LaneRole::AllMovements, lw)
                };
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role: Some(role),
                    direction: left_dir,
                    u_lo: cursor_l - w,
                    u_hi: cursor_l,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                cursor_l -= w;
            }
        }

        // A kerbside track and parking on the same side reverse the usual
        // strip order. Reserve their measured widths before fitting the lanes.
        let tracks = if surveyed_frontages && c.level_kind == LevelKind::Ground
            && !c.kerb_free && !c.rural_verge_ditch && !c.shared_plaza
            && !c.roundabout && !c.is_motorway_or_ramp()
        {
            c.kerbside_tracks.map(|t| t.filter(|v| {
                [v.total_m, v.buffer_m, v.gutter_m, v.parking_m]
                    .iter().all(|w| w.is_finite() && *w >= 0.0)
                    && v.total_m > v.buffer_m + v.gutter_m
            }))
        } else {
            [None; 2]
        };
        // Add bike lanes + buffers (on-carriageway or separated Class IV / CROW tracks).
        let (bw, buf_w) = if c.bike_separated { (bike_sep_w, bike_buf_w) } else { (bike_w, 0.0) };
        if c.bike_right && tracks[0].is_none() {
            if buf_w > 0.0 {
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::BikeBuffer,
                    role: None,
                    direction: 0,
                    u_lo: cursor_r,
                    u_hi: cursor_r + buf_w,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                cursor_r += buf_w;
            }
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::BikeOnly,
                role: Some(LaneRole::BikeOnly),
                direction: right_dir,
                u_lo: cursor_r,
                u_hi: cursor_r + bw,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
            cursor_r += bw;
        }
        if c.bike_left && tracks[1].is_none() {
            if buf_w > 0.0 {
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::BikeBuffer,
                    role: None,
                    direction: 0,
                    u_lo: cursor_l - buf_w,
                    u_hi: cursor_l,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                cursor_l -= buf_w;
            }
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::BikeOnly,
                role: Some(LaneRole::BikeOnly),
                direction: left_dir,
                u_lo: cursor_l - bw,
                u_hi: cursor_l,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
            cursor_l -= bw;
        }

        // Add curbside parking strips (never on motorways, bridges, tunnels, or rural ditches).
        let allow_parking = c.level_kind == LevelKind::Ground
            && !c.is_motorway_or_ramp()
            && !c.rural_verge_ditch
            && !c.roundabout;
        if allow_parking && tracks[0].is_none() && c.parking_right != ParkingSideHint::None {
            let pw = match c.parking_right {
                ParkingSideHint::Parallel | ParkingSideHint::LoadingZone => lane_parking_w,
                ParkingSideHint::Angled45 | ParkingSideHint::Angled60 | ParkingSideHint::Perpendicular90 => {
                    rb.parking_offstreet_stall()?.1
                }
                ParkingSideHint::None => 0.0,
            };
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Parking,
                role: None,
                direction: right_dir,
                u_lo: cursor_r,
                u_hi: cursor_r + pw,
                parking_hint: c.parking_right,
            });
            ord += 1;
            cursor_r += pw;
        }
        if allow_parking && tracks[1].is_none() && c.parking_left != ParkingSideHint::None {
            let pw = match c.parking_left {
                ParkingSideHint::Parallel | ParkingSideHint::LoadingZone => lane_parking_w,
                ParkingSideHint::Angled45 | ParkingSideHint::Angled60 | ParkingSideHint::Perpendicular90 => {
                    rb.parking_offstreet_stall()?.1
                }
                ParkingSideHint::None => 0.0,
            };
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Parking,
                role: None,
                direction: left_dir,
                u_lo: cursor_l - pw,
                u_hi: cursor_l,
                parking_hint: c.parking_left,
            });
            ord += 1;
            cursor_l -= pw;
        }

        let barrier_fwy = is_barrier_freeway(c);
        // Emergency shoulders on barrier freeways, ramps, and rural roads.
        if barrier_fwy || c.rural_verge_ditch {
            let (sh_l, sh_r) = if c.level_kind == LevelKind::Ramp {
                (ramp_sh_l, ramp_sh_r)
            } else {
                (shoulder_r, shoulder_r)
            };
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::EmergencyShoulder,
                role: Some(LaneRole::EmergencyShoulder),
                direction: right_dir,
                u_lo: cursor_r,
                u_hi: cursor_r + sh_r,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
            cursor_r += sh_r;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::EmergencyShoulder,
                role: Some(LaneRole::EmergencyShoulder),
                direction: left_dir,
                u_lo: cursor_l - sh_l,
                u_hi: cursor_l,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
            cursor_l -= sh_l;
        }

        // Gutter pan on curbed streets.
        let has_kerb = !c.kerb_free && !c.rural_verge_ditch && !c.shared_plaza && !barrier_fwy;
        if has_kerb {
            for (track, cursor, sign, dir) in [
                (tracks[0], &mut cursor_r, 1.0, right_dir),
                (tracks[1], &mut cursor_l, -1.0, left_dir),
            ] {
                let mut add = |kind, width: f64, direction, role, parking_hint| {
                    if width <= 0.0 {
                        return;
                    }
                    let next = *cursor + sign * width;
                    strips.push(StripSpec {
                        ordinal: ord,
                        kind,
                        role,
                        direction,
                        u_lo: (*cursor).min(next),
                        u_hi: (*cursor).max(next),
                        parking_hint,
                    });
                    ord += 1;
                    *cursor = next;
                };
                if let Some(t) = track {
                    let bike = t.total_m - t.buffer_m - t.gutter_m;
                    add(StripKind::Parking, t.parking_m, dir, None, ParkingSideHint::Parallel);
                    add(StripKind::BikeBuffer, t.buffer_m, 0, None, ParkingSideHint::None);
                    add(StripKind::BikeOnly, bike, dir, Some(LaneRole::BikeOnly), ParkingSideHint::None);
                }
                let gutter = track.map_or(gutter_w, |t| t.gutter_m);
                add(StripKind::Gutter, gutter, 0, None, ParkingSideHint::None);
            }
        }

        let mut carriage_right_m = cursor_r;
        let mut carriage_left_m = -cursor_l;

        // Kerb / barrier / sidewalk zones / rural verge+ditch.
        let mut kerb_l = 0.0;
        let mut kerb_r = 0.0;
        let mut walk_l = 0.0;
        let mut walk_r = 0.0;
        let mut verge_l = 0.0;
        let mut verge_r = 0.0;

        if barrier_fwy {
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Barrier,
                role: None,
                direction: 0,
                u_lo: cursor_r,
                u_hi: cursor_r + barrier_w,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Barrier,
                role: None,
                direction: 0,
                u_lo: cursor_l - barrier_w,
                u_hi: cursor_l,
                parking_hint: ParkingSideHint::None,
            });
            kerb_l = barrier_w;
            kerb_r = barrier_w;
        } else if c.rural_verge_ditch {
            let vw = rb.sidewalk_width_residential()?;
            let dw = rb.sidewalk_furnishing_min()?;
            for (is_right, base) in [(true, cursor_r), (false, cursor_l)] {
                let sgn = if is_right { 1.0 } else { -1.0 };
                let v0 = base;
                let v1 = base + sgn * vw;
                let d1 = v1 + sgn * dw;
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::Verge,
                    role: None,
                    direction: 0,
                    u_lo: v0.min(v1),
                    u_hi: v0.max(v1),
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::Ditch,
                    role: None,
                    direction: 0,
                    u_lo: v1.min(d1),
                    u_hi: v1.max(d1),
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
            }
            verge_l = vw + dw;
            verge_r = vw + dw;
        } else if has_kerb {
            let default_sw = sidewalk_width_for_class(c, rb)?;
            // Survey inputs are normalized to the curb face. SF Better Streets
            // also defines its class defaults from that face. Preserve clear
            // width when using other jurisdictions' fallback walk dimensions.
            let walk = |survey: Option<f64>| {
                if !surveyed_frontages {
                    return survey.unwrap_or(default_sw);
                }
                match survey.filter(|w| w.is_finite() && *w >= 0.0) {
                    Some(width) => (width - curb_h).max(0.0),
                    None if rb.meta.sidewalk_width_includes_curb => (default_sw - curb_h).max(0.0),
                    None => default_sw,
                }
            };
            let sw_l = walk(c.sidewalk_left_m);
            let sw_r = walk(c.sidewalk_right_m);
            kerb_l = curb_h;
            kerb_r = curb_h;

            for (is_right, base, sw) in [(true, cursor_r, sw_r), (false, cursor_l, sw_l)] {
                let sgn = if is_right { 1.0 } else { -1.0 };
                let k0 = base;
                let k1 = base + sgn * curb_h;
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::Kerb,
                    role: None,
                    direction: 0,
                    u_lo: k0.min(k1),
                    u_hi: k0.max(k1),
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                if sw >= through_min || (surveyed_frontages && sw > 0.0) {
                    let mut u = k1;
                    let avail = sw;
                    let f_w = if avail >= through_min + furn_z + front_z { furn_z } else { 0.0 };
                    let e_w = if avail >= through_min + f_w + edge_z { edge_z } else { 0.0 };
                    let fr_w = if avail >= through_min + f_w + e_w + front_z { front_z } else { 0.0 };
                    let th_w = (avail - f_w - e_w - fr_w).max(through_min.min(avail));
                    for (kind, w) in [
                        (StripKind::EdgeZone, e_w),
                        (StripKind::FurnishingPlanting, f_w),
                        (StripKind::SidewalkThroughway, th_w),
                        (StripKind::Frontage, fr_w),
                    ] {
                        if w > 1e-4 {
                            let next = u + sgn * w;
                            strips.push(StripSpec {
                                ordinal: ord,
                                kind,
                                role: None,
                                direction: 0,
                                u_lo: u.min(next),
                                u_hi: u.max(next),
                                parking_hint: ParkingSideHint::None,
                            });
                            ord += 1;
                            u = next;
                        }
                    }
                    let _ = ord;
                    if is_right {
                        walk_r = sw;
                    } else {
                        walk_l = sw;
                    }
                }
            }
        }

        // Ruled tapers (1->2 turn pocket splits, 2->1 zipper lane drops).
        let mut tapers = Vec::new();
        let len_m = c.length();
        match c.taper_hint {
            TaperHintKind::Split1To2LeftPocket => {
                let total_need = (turn_taper_m + turn_storage_m).min(len_m * 0.75);
                let s_start = (len_m - total_need).max(0.0);
                let s_end = (s_start + turn_taper_m.min(total_need * 0.6)).min(len_m);
                let (dl, dr) = match side {
                    DrivingSide::Right => (turn_w * 0.5, turn_w * 0.5),
                    DrivingSide::Left => (turn_w * 0.5, turn_w * 0.5),
                };
                tapers.push(TaperSpan {
                    kind: TaperKind::TurnPocket,
                    s_start,
                    s_end,
                    delta_left_m: dl,
                    delta_right_m: dr,
                    expanding: true,
                    pocket_role: Some(LaneRole::LeftTurnOnly),
                    merge_priority: MergePriority::RightYields,
                });
            }
            TaperHintKind::Split1To2RightPocket => {
                let total_need = (turn_taper_m + turn_storage_m).min(len_m * 0.75);
                let s_start = (len_m - total_need).max(0.0);
                let s_end = (s_start + turn_taper_m.min(total_need * 0.6)).min(len_m);
                tapers.push(TaperSpan {
                    kind: TaperKind::TurnPocket,
                    s_start,
                    s_end,
                    delta_left_m: turn_w * 0.5,
                    delta_right_m: turn_w * 0.5,
                    expanding: true,
                    pocket_role: Some(LaneRole::RightTurnOnly),
                    merge_priority: MergePriority::LeftYields,
                });
            }
            TaperHintKind::Drop2To1Zipper => {
                let drop_len = rb.taper_lane_reduction(speed_mps, lw)?.min(len_m * 0.8);
                let s_start = (len_m - drop_len).max(0.0);
                // Narrow cleanly from full width at `s_start` down to target reduced width at `len_m`
                // so the downstream narrower corridor welds with 0.0 mm width & crown step!
                let drop_l = if left_n >= 2 { lw } else { (carriage_left_m - lw).max(0.0).min(lw * 0.5) };
                let drop_r = if right_n >= 2 { lw } else { (carriage_right_m - lw).max(0.0).min(lw * 0.5) };
                carriage_left_m = (carriage_left_m - drop_l).max(lw * 0.5);
                carriage_right_m = (carriage_right_m - drop_r).max(lw * 0.5);
                tapers.push(TaperSpan {
                    kind: TaperKind::Drop2To1,
                    s_start,
                    s_end: len_m,
                    delta_left_m: drop_l,
                    delta_right_m: drop_r,
                    expanding: false,
                    pocket_role: None,
                    merge_priority: MergePriority::ZipperAlternate,
                });
            }
            TaperHintKind::None => {}
        }

        // Sort strips strictly from left (-u) to right (+u) for canonical ordering.
        strips.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo).then(a.ordinal.cmp(&b.ordinal)));

        let mut sec = CorridorSection {
            corridor_idx: ci,
            corridor_id: c.id,
            driving_side: side,
            strips,
            carriage_left_m,
            carriage_right_m,
            kerb_width_left_m: kerb_l,
            kerb_width_right_m: kerb_r,
            walk_left_m: walk_l,
            walk_right_m: walk_r,
            verge_left_m: verge_l,
            verge_right_m: verge_r,
            has_kerb,
            speed_limit_mps: speed_mps,
            tapers,
        };
        // Always center the initial carriageway symmetrically on u = 0 (when no explicit
        // pre-computed Drop2To1 taper already adjusted base width) so curbs match surveyed
        // curb-to-curb road centerlines even for asymmetric lane/parking counts.
        if sec.tapers.is_empty() {
            sec.repack_strips();
        }
        // Honor surveyed corridor width cleanly: narrow through the Shedding Ladder (never
        // squashing below vehicle minimum!), and symmetrically expand surviving motor lanes
        // to match surveyed `w_ov` whenever initial strips or discrete shedding undershoot it.
        if let Some(w_ov) = c.width_override_m {
            // Keep the existing upper validity bound for survey imports.
            let valid_width = w_ov.is_finite() && w_ov <= 48.0;
            let fit = surveyed_frontages
                && sec.has_kerb
                && c.level_id == 0
                && matches!(c.level_kind, LevelKind::Ground | LevelKind::Ramp)
                && sec.tapers.is_empty()
                && valid_width
                && w_ov >= crate::validate::SEDAN_MIN_LANE_M;
            if fit && fit_carriageway(&mut sec, w_ov, rb)? {
                sections.push(sec);
                continue;
            }
            let cur_w = sec.carriage_left_m + sec.carriage_right_m;
            if w_ov.is_finite() && w_ov >= crate::validate::SEDAN_MIN_LANE_M && w_ov < cur_w - 0.1 {
                let half_budget = 0.5 * w_ov;
                let _ = sec.apply_shedding_ladder(Some(half_budget), Some(half_budget), rb)?;
                if fit {
                    fit_carriageway(&mut sec, w_ov, rb)?;
                }
            }
            let cur_w2 = sec.carriage_left_m + sec.carriage_right_m;
            if valid_width && w_ov > cur_w2 + 0.15 {
                let extra = w_ov - cur_w2;
                let motor_count = sec
                    .strips
                    .iter()
                    .filter(|s| s.kind.is_drivable_motor_lane())
                    .count();
                if motor_count > 0 {
                    let per_lane = extra / motor_count as f64;
                    for s in &mut sec.strips {
                        if s.kind.is_drivable_motor_lane() {
                            s.u_hi += per_lane;
                        }
                    }
                    sec.repack_strips();
                }
            }
        }
        sections.push(sec);
    }

    // Add automatic smooth width-change tapers ONLY at collinear 2-leg through joints on the
    // same street/class where adjacent motor corridors have a realistic lane-width change
    // (never at 90° L-corners like Geneva Ave & Santos St, and never crushing an 8-lane
    // motorway like Presidio Pkwy down to a 1-lane slip!).
    let norm_street_name = |s: &str| -> String {
        let t = s.trim().to_ascii_lowercase();
        for suf in [" eb", " wb", " nb", " sb"] {
            if let Some(stripped) = t.strip_suffix(suf) {
                return stripped.trim().to_string();
            }
        }
        t
    };
    for cl in &net.clusters {
        if cl.legs.len() != 2 {
            continue;
        }
        let a = cl.legs[0];
        let b = cl.legs[1];
        let ca = &net.corridors[a.corridor_idx];
        let cb = &net.corridors[b.corridor_idx];
        if ca.is_pedestrian_only()
            || cb.is_pedestrian_only()
            || ca.is_motorway_or_ramp()
            || cb.is_motorway_or_ramp()
        {
            continue;
        }
        // Require genuinely collinear through-continuation (within ~41° of straight).
        let cos_bend = crate::geom2d::dot(a.out_dir, b.out_dir).clamp(-1.0, 1.0);
        if cos_bend > -0.75 {
            continue;
        }
        // Require matching street identity or matching highway class so an arterial never
        // gets crushed to match an unrelated residential/service side street.
        let na = norm_street_name(&ca.name);
        let nb = norm_street_name(&cb.name);
        let same_name = !na.is_empty() && !na.starts_with("sf rd ") && na == nb;
        let same_class = ca.highway == cb.highway;
        if !same_name && !same_class {
            continue;
        }
        let wa_l = sections[a.corridor_idx].carriage_left_m;
        let wb_l = sections[b.corridor_idx].carriage_left_m;
        let wa_r = sections[a.corridor_idx].carriage_right_m;
        let wb_r = sections[b.corridor_idx].carriage_right_m;
        let min_tot = (wa_l + wa_r).min(wb_l + wb_r);
        let max_tot = (wa_l + wa_r).max(wb_l + wb_r);
        if min_tot < crate::validate::SEDAN_MIN_LANE_M || min_tot < max_tot * 0.45 {
            continue;
        }
        let diff = (wa_l - wb_l).abs().max((wa_r - wb_r).abs());
        if diff > 0.25 && diff <= 5.0 {
            // Apply ruled transition on the wider corridor approaching the joint, capped so
            // consecutive surveyed blocks hold their full width over >= 75% of the block span.
            let (wider_leg, narrow_l, narrow_r) = if (wa_l + wa_r) > (wb_l + wb_r) {
                (a, wb_l, wb_r)
            } else {
                (b, wa_l, wa_r)
            };
            let sec = &mut sections[wider_leg.corridor_idx];
            if sec.tapers.is_empty() {
                let len_m = net.corridors[wider_leg.corridor_idx].length();
                let taper_len = rb
                    .taper_lane_reduction(sec.speed_limit_mps, diff)?
                    .min(len_m * 0.25)
                    .min(12.0);
                let dl = (sec.carriage_left_m - narrow_l).max(0.0);
                let dr = (sec.carriage_right_m - narrow_r).max(0.0);
                // Base shifts to narrower end and tapers up away from the joint.
                sec.carriage_left_m -= dl;
                sec.carriage_right_m -= dr;
                if wider_leg.at_start {
                    sec.tapers.push(TaperSpan {
                        kind: TaperKind::WidthChange,
                        s_start: 0.0,
                        s_end: taper_len,
                        delta_left_m: dl,
                        delta_right_m: dr,
                        expanding: true,
                        pocket_role: None,
                        merge_priority: MergePriority::ZipperAlternate,
                    });
                } else {
                    sec.tapers.push(TaperSpan {
                        kind: TaperKind::WidthChange,
                        s_start: (len_m - taper_len).max(0.0),
                        s_end: len_m,
                        delta_left_m: dl,
                        delta_right_m: dr,
                        expanding: false,
                        pocket_role: None,
                        merge_priority: MergePriority::ZipperAlternate,
                    });
                }
            }
        }
    }

    Ok(sections)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::build_world_hardset_network;
    use crate::network::clean_network;

    #[test]
    fn surveyed_frontages_match_road_walk_and_curb_meshes_in_all_rulebooks() {
        use crate::heights::FlatElevation;
        use crate::ingest::{GlobalFrame, SourceNetwork, SourceWay};
        use crate::{StreetscapeBuildOptions, StreetscapeWorld, SurfaceKind};

        for id in ["us-ca-sf", "jp-tokyo", "nl-amsterdam", "un-vienna-baseline"] {
            let rb = Rulebook::bundled(id).unwrap();
            let mut src = SourceNetwork::empty("walk", id, GlobalFrame::at_lat_lon(0.0, 0.0, 1.0));
            let mut way = SourceWay::simple("a", "A", "residential", vec![[8.0, 64.0], [120.0, 64.0]]);
            way.lanes = Some(2);
            let left = rb.sidewalk_width_commercial().unwrap();
            let right = rb.sidewalk_throughway_min().unwrap();
            let curb = rb.curb_height().unwrap();
            way.sidewalk_left_m = Some(left);
            way.sidewalk_right_m = Some(right);
            src.ways.push(way);
            let legacy = build_sections(&clean_network(&src, &rb).unwrap(), &rb).unwrap();
            let nominal = legacy[0].carriage_left_m + legacy[0].carriage_right_m;
            for width in [nominal - curb / 4.0, nominal + curb / 4.0] {
                src.ways[0].width_m = Some(width);
                let world = StreetscapeWorld::build_with_build_options(
                    &src, &rb, &FlatElevation(0.0),
                    StreetscapeBuildOptions { surveyed_frontages: true, ..Default::default() },
                ).unwrap();
                let sec = &world.sections[0];
                let half = width * 0.5;
                assert!((sec.carriage_left_m - half).abs() < 1e-8, "{id} {width}");
                assert!((sec.carriage_right_m - half).abs() < 1e-8);
                assert!((sec.walk_left_m + sec.kerb_width_left_m - left).abs() < 1e-8);
                assert!((sec.walk_right_m + sec.kerb_width_right_m - right).abs() < 1e-8);
                let mesh = &world.meshes.tiles[&(0, 0)];
                let flow = world.heights.road_lift_m - world.heights.gutter_depth_m;
                let top = flow + curb;
                for (side, walk) in [(-1.0, left), (1.0, right)] {
                    let face = 64.0 + side * half;
                    let back = face + side * walk;
                    let y = top + rb.sidewalk_cross_slope().unwrap() * walk;
                    for (kind, z, height) in [
                        (SurfaceKind::CurbFace, face, flow),
                        (SurfaceKind::CurbFace, face, top),
                        (SurfaceKind::Sidewalk, back, y),
                    ] {
                        // Geometry is snapped to a millimetre before packing into f32.
                        assert!(mesh.positions.iter().zip(&mesh.semantics).any(|(p, sem)| {
                            sem.surface_kind == kind as u8
                                && (p[2] as f64 - z).abs() < 0.001
                                && (p[1] as f64 - height).abs() < 0.001
                        }), "{id} {kind:?} missing z={z} y={height}");
                    }
                }
            }
            src.ways[0].sidewalk_left_m = Some(0.0);
            src.ways[0].sidewalk_right_m = None;
            let net = clean_network(&src, &rb).unwrap();
            let sec = &build_sections_with_frontages(&net, &rb, true).unwrap()[0];
            assert_eq!(sec.walk_left_m, 0.0);
            let width = rb.sidewalk_width_residential().unwrap();
            let expected = if id == "us-ca-sf" { width - curb } else { width };
            assert!((sec.walk_right_m - expected).abs() < 1e-8);
        }
    }

    #[test]
    fn rht_and_lht_mirror_lane_directions_automatically() {
        let src_sf = build_world_hardset_network("lane-split-1to2-turn-pocket").unwrap();
        let rb_sf = Rulebook::bundled("us-ca-sf").unwrap();
        let sec_sf = build_sections(&clean_network(&src_sf, &rb_sf).unwrap(), &rb_sf).unwrap();

        let src_jp = build_world_hardset_network("tokyo-shinjuku-lht-arterial").unwrap();
        let rb_jp = Rulebook::bundled("jp-tokyo").unwrap();
        let sec_jp = build_sections(&clean_network(&src_jp, &rb_jp).unwrap(), &rb_jp).unwrap();

        let sf_pos: Vec<_> = sec_sf[0].strips.iter().filter(|s| s.kind.is_drivable_motor_lane() && s.center_u() > 0.0).collect();
        let jp_pos: Vec<_> = sec_jp[0].strips.iter().filter(|s| s.kind.is_drivable_motor_lane() && s.center_u() > 0.0).collect();
        assert!(sf_pos.iter().all(|s| s.direction == 1), "RHT right side must carry +1 forward travel");
        assert!(jp_pos.iter().all(|s| s.direction == -1), "LHT right side must carry -1 opposite travel");
    }

    #[test]
    fn lane_drop_and_turn_pocket_generate_ruled_tapers_from_rulebook() {
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let src_drop = build_world_hardset_network("lane-drop-2to1-zipper-merge").unwrap();
        let sec_drop = build_sections(&clean_network(&src_drop, &rb).unwrap(), &rb).unwrap();
        assert!(sec_drop.iter().any(|s| s.tapers.iter().any(|t| t.kind == TaperKind::Drop2To1)));

        let src_split = build_world_hardset_network("lane-split-1to2-turn-pocket").unwrap();
        let sec_split = build_sections(&clean_network(&src_split, &rb).unwrap(), &rb).unwrap();
        assert!(sec_split.iter().any(|s| s.tapers.iter().any(|t| t.kind == TaperKind::TurnPocket)));
    }
}
