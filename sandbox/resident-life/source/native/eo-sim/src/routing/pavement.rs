//! Optional offline survey for a stationary, fully loaded district.
use super::*;

type End = (FootwayId, u8);
const RANGE: f64 = 6.;

#[derive(Clone, Debug)]
pub(crate) struct WalkGap {
    pub(super) start: f64,
    pub(super) end: f64,
    pub(super) lower_stop: Option<f64>,
    pub(super) upper_stop: Option<f64>,
}

impl Network {
    /// Mark narrow joins for through trips only. A partial itinerary
    /// cannot reserve space on these passages as a waiting area.
    pub fn reserve_through_links(&mut self, narrow: impl Fn(P2, P2) -> bool) -> Vec<(End, End)> {
        self.end_stationary_walks();
        let mut pairs = vec![];
        for (&a, links) in &self.pavement_links {
            for &b in links {
                if a < b && narrow(foot_kerb_pos(self, a.0, a.1), foot_kerb_pos(self, b.0, b.1)) {
                    pairs.push((a, b));
                }
            }
        }
        pairs.sort_unstable();
        self.through_links.clear();
        for &(a, b) in &pairs {
            self.through_links.extend([(a, b), (b, a)]);
        }
        pairs
    }

    /// Match existing legal crossings to the rendered band's center and
    /// unit normal. The callback distinguishes ramp (Some(true)), pavement
    /// including the roadway (Some(false)) and unsupported ground (None).
    /// Run after the kerb survey on the same stationary street delivery.
    pub fn survey_painted_crossings(
        &mut self,
        bands: &[(P2, P2)],
        ramp: impl Fn(P2) -> Option<bool>,
    ) -> Vec<(FootwayId, FootwayId, u8, f64, f64)> {
        self.end_stationary_walks();
        self.crossing_ramps.clear();
        let mut accepted = vec![];
        let (Some(map), Some(_)) = (&self.walk_map, &self.surveyed_kerbs) else {
            return accepted;
        };
        let (Some(blocked), Some(height), Some(sidewalk), Some(_)) =
            (&map.blocked, &map.elevation, &map.sidewalk, &map.pavement)
        else {
            return accepted;
        };
        for id in self.alive_footways() {
            for end in 0..2u8 {
                let Some(far) = crossing_legal(self, id, end) else {
                    continue;
                };
                if far <= id || crossing_legal(self, far, end) != Some(id) {
                    continue;
                }
                let anchor = foot_kerb_pos(self, id, end);
                let mut best = None;
                for &(center, normal) in bands {
                    if geom::hypot(center[0] - anchor[0], center[1] - anchor[1]) > 20.
                        || (geom::hypot(normal[0], normal[1]) - 1.).abs() > 0.001
                        || !center.into_iter().chain(normal).all(f64::is_finite)
                    {
                        continue;
                    }
                    let project = |way| {
                        let f = &self.footways[way as usize];
                        let (arc, p, _) = project_on_polyline(&f.pts, &f.cum, center);
                        let (lo, hi) = surveyed_range(self, way);
                        let dist = if end == 0 { arc } else { f.length - arc };
                        let delta = (dist - f.ends[end as usize].crossing_arc).abs();
                        ((lo..=hi).contains(&arc)
                            && delta <= 4.6
                            && f.activity.deck_height_m <= 0.05
                            && sidewalk(p)
                            && map.street_support(p))
                        .then_some((arc, p, delta))
                    };
                    let (Some((near_arc, a, da)), Some((far_arc, b, db))) =
                        (project(id), project(far))
                    else {
                        continue;
                    };
                    let (x, z) = (b[0] - a[0], b[1] - a[1]);
                    let len = geom::hypot(x, z);
                    let (mx, mz) = (center[0] - a[0], center[1] - a[1]);
                    let along = (mx * x + mz * z) / len;
                    if !(2.0..=36.).contains(&len)
                        || (x * normal[1] - z * normal[0]).abs() > 0.10 * len
                        || (mx * z - mz * x).abs() > 0.35 * len
                        || !(0.30 * len..=0.70 * len).contains(&along)
                    {
                        continue;
                    }
                    let n = (len / 0.02).ceil() as usize;
                    let clear = [0., -0.28, 0.28].into_iter().all(|u| {
                        let at = |t: f64| [a[0] + t * x - u * z / len, a[1] + t * z + u * x / len];
                        if !map.clear(at(0.), at(1.)) || !sidewalk(at(0.)) || !sidewalk(at(1.)) {
                            return false;
                        }
                        let mut last = height(at(0.));
                        let mut banks = [false; 2];
                        for k in 0..=n {
                            let p = at(k as f64 / n as f64);
                            let Some(on_ramp) = ramp(p) else { return false };
                            let y = height(p);
                            if blocked(p) || !y.is_finite() || (last - y).abs() > 0.08 {
                                return false;
                            }
                            if on_ramp {
                                banks[usize::from(2 * k > n)] = true;
                            }
                            last = y;
                        }
                        banks == [true, true]
                    });
                    if clear && best.is_none_or(|(d, _, _)| da + db < d) {
                        best = Some((da + db, near_arc, far_arc));
                    }
                }
                if let Some((_, near_arc, far_arc)) = best {
                    // A short arm can put a single painted band within
                    // reach of two distinct junctions. Without unambiguous
                    // ownership, keep both original crossing decisions.
                    if end == 1 && accepted.last() == Some(&(id, far, 0, near_arc, far_arc)) {
                        accepted.pop();
                    } else {
                        accepted.push((id, far, end, near_arc, far_arc));
                    }
                }
            }
        }
        for &(a, b, end, s, t) in &accepted {
            self.crossing_ramps.insert((a, end), (s, t));
            self.crossing_ramps.insert((b, end), (t, s));
        }
        accepted
    }

    /// Repair short sidewalk seams only when the caller can positively
    /// identify a sidewalk or ramp. The entrance predicate also permits
    /// unclassified ground and is not sufficient evidence for a link.
    /// Run after the last tile is added, outside the simulation tick.
    /// Tile mutations invalidate the survey before footway IDs can be reused.
    pub fn survey_sidewalk_seams(&mut self, sidewalk: impl Fn(P2) -> bool) -> Vec<(End, End)> {
        self.end_stationary_walks();
        self.crossing_ramps.clear();
        self.through_links.clear();
        self.pavement_links.clear();
        self.surveyed_kerbs = None;
        let Some(map) = &self.walk_map else {
            return Vec::new();
        };
        let (Some(blocked), Some(elevation)) = (&map.blocked, &map.elevation) else {
            return Vec::new();
        };
        // At some drawn junctions the analytical kerb is still in the
        // carriageway. Retreat a short distance along this same sidewalk.
        // Keep the original crossing legality, node, road and footway IDs.
        let mut stops = HashMap::new();
        for i in self.alive_footways() {
            let fw = &self.footways[i as usize];
            if !fw.routable || fw.activity.deck_height_m > 0.05 || fw.pts.len() < 2 {
                continue;
            }
            let (lo, hi) = footway_usable_range(fw);
            for (e, begin, sign) in [(0u8, lo, 1.), (1, hi, -1.)] {
                // A corner has an approach even if crossing this road
                // is prohibited. A clipped private endpoint has no such
                // junction and cannot acquire a crossing by moving it.
                let node = fw.ends[e as usize].node;
                if !self
                    .foot_nodes
                    .get(node as usize)
                    .is_some_and(|n| n.ends.len() > 1)
                    && crossing_legal(self, i, e).is_none()
                {
                    continue;
                }
                let point = |arc| {
                    let (x, z, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, arc);
                    [x, z]
                };
                let first = point(begin);
                if sidewalk(first) || blocked(first) {
                    continue;
                }
                for k in 1..=18 {
                    let delta = k as f64 * 0.08;
                    if delta + 0.2 > 0.5 * (hi - lo) {
                        break;
                    }
                    let arc = begin + sign * delta;
                    let ok = [0., 0.08, 0.16].into_iter().all(|d| {
                        let p = point(arc + sign * d);
                        sidewalk(p) && !blocked(p) && map.clear(p, p)
                    });
                    if ok {
                        stops.insert((i, e), arc + sign * 0.08);
                        break;
                    }
                }
            }
        }
        self.surveyed_kerbs = Some(stops);
        let mut cells: HashMap<(i32, i32), Vec<(End, P2)>> = HashMap::new();
        let mut pairs = Vec::new();
        for i in self.alive_footways() {
            let a = &self.footways[i as usize];
            if !a.routable || a.activity.deck_height_m > 0.05 || a.pts.len() < 2 {
                continue;
            }
            for e in 0..2u8 {
                let Some(node) = self.foot_nodes.get(a.ends[e as usize].node as usize) else {
                    continue;
                };
                let p = foot_kerb_pos(self, i, e);
                let x = (p[0] / RANGE).floor() as i32;
                let z = (p[1] / RANGE).floor() as i32;
                for u in x - 1..=x + 1 {
                    for v in z - 1..=z + 1 {
                        for &((j, d), q) in cells.get(&(u, v)).into_iter().flatten() {
                            let b = &self.footways[j as usize];
                            let other = &self.foot_nodes[b.ends[d as usize].node as usize];
                            if i == j
                                || a.cross.contains(&j)
                                || b.cross.contains(&i)
                                || (a.segment == b.segment && a.road_side != b.road_side)
                            {
                                continue;
                            }
                            let length = geom::hypot(p[0] - q[0], p[1] - q[1]);
                            if length > RANGE || !length.is_finite() {
                                continue;
                            }
                            if node.key == other.key {
                                if same_corner(self, node, (i, e), (j, d)) {
                                    continue;
                                }
                                let angle =
                                    |pt: P2| (pt[1] - node.pos[1]).atan2(pt[0] - node.pos[0]);
                                if road_between(
                                    self,
                                    &node.key,
                                    angle(p),
                                    normalize_angle(angle(q) - angle(p)),
                                ) {
                                    continue;
                                }
                            } else if node.ends.len() != 1 && other.ends.len() != 1 {
                                continue;
                            }
                            // Three tracks across a shoulder-width strip. Never infer
                            // walkability from a missing tile, a verge or a building.
                            let n = (length / 0.08).ceil().max(1.) as usize;
                            let normal = if length > 1e-6 {
                                [(p[1] - q[1]) / length, (q[0] - p[0]) / length]
                            } else {
                                a.normal
                            };
                            let clear = [0., -0.28, 0.28].into_iter().all(|shift| {
                                let at = |t: f64| {
                                    [
                                        p[0] + t * (q[0] - p[0]) + shift * normal[0],
                                        p[1] + t * (q[1] - p[1]) + shift * normal[1],
                                    ]
                                };
                                if !map.clear(at(0.), at(1.)) {
                                    return false;
                                }
                                let mut last = elevation(at(0.));
                                (0..=n).all(|k| {
                                    let pos = at(k as f64 / n as f64);
                                    if !sidewalk(pos) || blocked(pos) {
                                        return false;
                                    }
                                    let y = elevation(pos);
                                    let ok = (y - last).abs() <= 0.08;
                                    last = y;
                                    ok
                                })
                            });
                            if clear {
                                pairs.push(((j, d), (i, e)))
                            }
                        }
                    }
                }
                cells.entry((x, z)).or_default().push(((i, e), p));
            }
        }
        for &(a, b) in &pairs {
            self.pavement_links.entry(a).or_default().push(b);
            self.pavement_links.entry(b).or_default().push(a);
        }
        pairs
    }
}

impl Network {
    /// Reject transit across a persistent pinch point, not the whole street.
    /// Keep both ends available to people already on the accessible side.
    /// Call on a stationary street delivery, after surveying its kerbs.
    pub fn survey_narrow_walks(&mut self) -> Vec<(FootwayId, f64)> {
        self.end_stationary_walks();
        self.crossing_ramps.clear();
        self.sidewalk_gaps.clear();
        self.sidewalk_offsets.clear();
        let Some(map) = &self.walk_map else {
            return vec![];
        };
        let (Some(blocked), Some(paved), Some(sidewalk)) =
            (&map.blocked, &map.pavement, &map.sidewalk)
        else {
            return vec![];
        };
        let mut stops = vec![];
        let mut offsets = HashMap::new();
        for id in self.alive_footways() {
            let fw = &self.footways[id as usize];
            if !fw.routable || fw.activity.deck_height_m > 0.05 || fw.pts.len() < 2 {
                continue;
            }
            let (lo, hi) = surveyed_range(self, id);
            // Kerb and corner movement has a separate geometry check.
            let mut arc = lo + 0.5;
            let mut prior = None;
            let mut road_start = None;
            let mut deviations = vec![];
            while arc < hi - 0.49 {
                let (x, z, dx, dz, _) = geom::at_arc(&fw.pts, &fw.cum, arc);
                // Missing mesh coverage is not proof of a wall. Only
                // investigate a known facade or road on the centerline.
                let center = [x, z];
                let on_road = !paved(center);
                let obstructed = blocked(center) || on_road;
                if on_road {
                    road_start.get_or_insert(arc);
                } else if let Some(start) = road_start.take()
                    && let Some(height) = &map.elevation
                    && arc - start >= 0.75
                    && arc - start <= 7.
                    && start > lo + 5.
                    && arc < hi - 5.
                {
                    // The sidewalk graph can clip a short driveway. A single
                    // clear cross section is insufficient. Prove the approach,
                    // the entire bypass and the return on the same pavement.
                    let left = start - 1.25;
                    let right = arc + 0.85;
                    let n = ((right - left + 7.) / 0.08).ceil() as usize;
                    let safe = |shift: f64| {
                        // The two-metre lookahead rounds off a lateral turn.
                        // Reserve another 12 cm outside the shoulder tracks
                        // to allow for the lag as the walker steers in.
                        [-0.40, -0.28, 0., 0.28, 0.40].into_iter().all(|shoulder| {
                            let mut prev = None;
                            (0..=n).all(|i| {
                                let station =
                                    left - 3.5 + (right - left + 7.) * i as f64 / n as f64;
                                let (x, z, dx, dz, _) = geom::at_arc(&fw.pts, &fw.cum, station);
                                let d = shoulder + shift * lateral_weight(left, right, station);
                                let p = [x - dz * d, z + dx * d];
                                let y = height(p);
                                let last = prev.replace((p, y));
                                sidewalk(p)
                                    && map.street_support(p)
                                    && y.is_finite()
                                    && last.is_none_or(|(q, h)| {
                                        (h - y).abs() <= 0.08 && map.clear(q, p)
                                    })
                            })
                        })
                    };
                    if let Some(offset) = (2..=12)
                        .flat_map(|i| [0.15 * i as f64, -0.15 * i as f64])
                        .find(|&d| safe(d))
                    {
                        deviations.push((left, right, offset));
                    }
                }
                let closed = obstructed
                    && !(-9..=9).any(|n| {
                        [0., -0.28, 0.28].into_iter().all(|side| {
                            let d = n as f64 * 0.15 + side;
                            let pt = [x - dz * d, z + dx * d];
                            sidewalk(pt) && !blocked(pt) && map.clear(pt, pt)
                        })
                    });
                if closed {
                    // Two consecutive sections 0.4 m apart exclude isolated
                    // triangle seams. No walking permission is granted here.
                    if let Some(prev) = prior {
                        stops.push((id, (arc + prev) * 0.5));
                    }
                    prior = Some(arc);
                } else {
                    prior = None;
                }
                arc += 0.4;
            }
            if !deviations.is_empty() {
                offsets.insert(id, deviations);
            }
        }
        self.sidewalk_offsets = offsets;
        // Coalesce adjacent samples once. A retry in a busy district
        // should not have to repeat a dozen surface queries per gap.
        let mut gaps: HashMap<FootwayId, Vec<WalkGap>> = HashMap::new();
        for &(id, arc) in &stops {
            let sections = gaps.entry(id).or_default();
            if let Some(prev) = sections.last_mut()
                && arc - prev.end <= 0.401
            {
                prev.end = arc;
            } else {
                sections.push(WalkGap {
                    start: arc,
                    end: arc,
                    lower_stop: None,
                    upper_stop: None,
                });
            }
        }
        for (&id, ranges) in &mut gaps {
            let f = &self.footways[id as usize];
            let (lo, hi) = surveyed_range(self, id);
            let berth = |edge: f64, dir: f64| {
                (0..=8)
                    .map(|i| edge + dir * (1.25 + 0.25 * i as f64))
                    .find(|&arc| {
                        if arc < lo || arc > hi {
                            return false;
                        }
                        let (x, z, dx, dz, _) = geom::at_arc(&f.pts, &f.cum, arc);
                        [0., -0.28, 0.28].into_iter().all(|d| {
                            let p = [x - dz * d, z + dx * d];
                            sidewalk(p) && map.street_support(p)
                        })
                    })
            };
            for section in ranges {
                section.lower_stop = berth(section.start, -1.);
                section.upper_stop = berth(section.end, 1.);
            }
        }
        self.sidewalk_gaps = gaps;
        stops
    }

    pub(super) fn walk_span_open(&self, way: FootwayId, a: f64, b: f64) -> bool {
        let Some(gaps) = self.sidewalk_gaps.get(&way) else {
            return true;
        };
        let left = a.min(b);
        let right = a.max(b);
        let i = gaps.partition_point(|gap| gap.end < left);
        gaps.get(i).is_none_or(|gap| gap.start > right)
    }
}

fn lateral_weight(left: f64, right: f64, arc: f64) -> f64 {
    let t = (1. - (left - arc).max(arc - right).max(0.) / 3.5).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

impl Network {
    pub(crate) fn sidewalk_offset(&self, way: FootwayId, arc: f64, ahead: f64) -> f64 {
        let Some(segments) = self.sidewalk_offsets.get(&way) else {
            return 0.;
        };
        for &(left, right, shift) in segments {
            let weight = lateral_weight(left, right, arc).max(lateral_weight(left, right, ahead));
            if weight > 0. {
                return shift * weight;
            }
        }
        0.
    }
}

impl Network {
    pub(super) fn supported_departure(&self, from: P2, start: &FootwayPoint, end: f64) -> bool {
        let Some(map) = &self.walk_map else {
            return false;
        };
        let (Some(sidewalk), Some(height)) = (&map.sidewalk, &map.elevation) else {
            return false;
        };
        let clear = |p: P2| sidewalk(p) && map.street_support(p);
        if !clear(from) || !map.street_stride(from, start.pos, false) {
            return false;
        }
        let mut prev = height(from);
        let n = (start.dist / 0.05).ceil().max(1.) as usize;
        for i in 1..=n {
            let t = i as f64 / n as f64;
            let p = [
                from[0] + t * (start.pos[0] - from[0]),
                from[1] + t * (start.pos[1] - from[1]),
            ];
            let y = height(p);
            if !clear(p) || !y.is_finite() || !prev.is_finite() || (y - prev).abs() > 0.08 {
                return false;
            }
            prev = y;
        }
        let f = &self.footways[start.footway as usize];
        let n = ((end - start.arc).abs() / 0.08).ceil().max(1.) as usize;
        [0., -0.28, 0.28].into_iter().all(|d| {
            let mut last = None;
            (0..=n).all(|i| {
                let arc = start.arc + (end - start.arc) * i as f64 / n as f64;
                let (x, z, dx, dz, _) = geom::at_arc(&f.pts, &f.cum, arc);
                let p = [x - dz * d, z + dx * d];
                let y = height(p);
                clear(p)
                    && y.is_finite()
                    && last
                        .replace((p, y))
                        .is_none_or(|(q, h)| (h - y).abs() <= 0.08 && map.clear(q, p))
            })
        })
    }
}

impl Network {
    /// At a partial route ending immediately after a crossing, keep the
    /// landing clear. Check this once on arrival, with current occupancy.
    /// Do not retarget a through walk, a door or a closed bank.
    pub(crate) fn crossing_wait_arc(
        &self,
        step: &FootStep,
        from: P2,
        wall: P2,
        vacant: impl Fn(P2) -> bool,
    ) -> Option<f64> {
        if step.transition != FootTransition::Cross
            || step.enter_end != step.exit_end
            || step.exit_end > 1
            || self.surveyed_kerbs.is_none()
        {
            return None;
        }
        let map = self.walk_map.as_ref()?;
        map.blocked.as_ref()?;
        map.pavement.as_ref()?;
        let fw = self.footways.get(step.footway as usize)?;
        if crossing_legal(self, step.footway, step.exit_end).is_none() {
            return None;
        }
        let (lo, hi) = surveyed_range(self, step.footway);
        let sign = if step.enter_end == 0 { 1. } else { -1. };
        // Fill from the far end so a follower need not pass through
        // the first resident. Keep room at the opposite corner as well.
        for offset in [3.95, 2.65, 1.35] {
            let arc = step.enter_arc + sign * offset;
            if arc < lo + 1.
                || arc > hi - 1.
                || !self.walk_span_open(step.footway, step.enter_arc, arc)
            {
                continue;
            }
            let (x, z, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, arc);
            let to = [x + wall[0], z + wall[1]];
            let d = geom::hypot(to[0] - from[0], to[1] - from[1]);
            if !(1.25..=4.4).contains(&d) || !vacant(to) {
                continue;
            }
            let normal = [(from[1] - to[1]) / d, (to[0] - from[0]) / d];
            if [0., -0.28, 0.28].into_iter().all(|s| {
                let shift = |p: P2| [p[0] + s * normal[0], p[1] + s * normal[1]];
                map.entrance_link(shift(from), shift(to))
            }) {
                return Some(arc);
            }
        }
        None
    }
}
