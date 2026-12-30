//! Opt-in isolated, directed bicycle lanes from measured painted bands.
//! No offset fallback and no inferred junction link across a trimmed mouth.
use super::{NativeSource, Seg};
use crate::{
    bikes::BICYCLE_PROFILE as BIKE,
    geom::{self, LaneRole, P2},
    network::{ControlKind, LaneBuild, NetworkBuild, PavementPatch, TileKey, VehicleEnvelope},
};
use eo_data::sim_source::TrafficRibbon;
use std::{collections::{BTreeMap, HashSet}, sync::Arc};

/// A single traced band on one source way, clipped to the drawn paint span.
/// Points are the actual band centreline, in either direction, not the OSM axis.
pub struct PaintedBand {
    pub way: String,
    pub cnn: u32,
    pub run: usize,
    pub marking: usize,
    pub width: f64,
    pub points: Vec<P2>,
}

#[derive(Default, serde::Serialize)]
pub struct PaintedAudit {
    pub input_bands: usize,
    pub accepted: Vec<String>,
    pub rejected: BTreeMap<&'static str, usize>,
    pub first: BTreeMap<&'static str, String>,
}

type Probe<'a> = dyn Fn(&PaintedBand, P2) -> Option<f64> + 'a;
type Failure = &'static str;

pub(super) struct Pass<'a> {
    bands: BTreeMap<(&'a str, u32), Vec<&'a PaintedBand>>,
    probe: &'a Probe<'a>,
    audit: PaintedAudit,
    prepared: Vec<Prepared>,
}

struct Prepared {
    lane: LaneBuild,
    heights: Vec<[f64; 2]>,
    patches: Vec<Arc<PavementPatch>>,
}

impl NativeSource {
    /// Use this instead of build() for a delivery with with_bikeways() and
    /// with_traffic_plan() installed. The probe must certify the specific
    /// marking and return the road elevation only at unobstructed points.
    /// Failed lanes are withheld. Legacy build() is unchanged.
    pub fn build_painted_bikeways(
        &self, tiles: &[TileKey], bands: &[PaintedBand], probe: &Probe<'_>,
    ) -> (NetworkBuild, PaintedAudit) {
        let mut pass = Pass {
            bands: BTreeMap::new(), probe,
            audit: PaintedAudit { input_bands: bands.len(), ..Default::default() },
            prepared: Vec::new(),
        };
        for band in bands {
            pass.bands.entry((&band.way, band.cnn)).or_default().push(band);
        }
        if self.bikeways.is_none() {
            pass.reject("missing_bikeway_index", "source");
        }
        let mut build = self.build_inner(tiles, Some(&mut pass));
        for p in pass.prepared {
            let index = build.lanes.len() as u32;
            pass.audit.accepted.push(p.lane.key.clone());
            build.vehicle_envelopes.push((index,
                VehicleEnvelope::new(BIKE.length_m + 0.5, p.lane.width)
                    .expect("validated bicycle envelope")));
            build.lane_surfaces.push((index, p.heights));
            build.lane_pavement_patches.push((index, p.patches));
            build.lanes.push(p.lane);
        }
        if !pass.audit.accepted.is_empty() {
            build.surface_clearance_m = Some(self.dims.surface_clearance_m);
        }
        (build, pass.audit)
    }
}

impl Pass<'_> {
    fn reject(&mut self, reason: Failure, id: &str) {
        *self.audit.rejected.entry(reason).or_default() += 1;
        self.audit.first.entry(reason).or_insert_with(|| id.into());
    }

    pub(super) fn add(
        &mut self, source: &NativeSource, segment: &Seg, cnn: u32, width: f64,
        offsets: &[(bool, f64)], want: &HashSet<TileKey>,
    ) {
        let road = &source.roads[segment.road as usize];
        let bands = self.bands.get(&(road.id.as_str(), cnn)).map(Vec::as_slice).unwrap_or_default();
        let matched = select(&segment.pts, bands, width, offsets);
        let selected = match matched {
            Ok(m) => m,
            Err(reason) => return self.reject(reason, &segment.key),
        };
        let patches: Vec<_> = source.traffic_sections.get(&road.id).into_iter().flatten()
            .filter_map(|s| s.ribbon.as_ref().and_then(pavement))
            .collect();
        if patches.is_empty() {
            return self.reject("missing_drawn_ribbon", &segment.key);
        }
        // Validate the complete pair before publishing either direction.
        let mut ready = Vec::new();
        for (i, (band, points)) in selected.into_iter().enumerate() {
            let start_node = points[0];
            let end_node = *points.last().unwrap();
            let tile = TileKey::of(end_node[0], end_node[1]);
            let dir = if offsets[i].0 { "reverse" } else { "forward" };
            let lane = LaneBuild {
                key: format!("{}-bike-{}-{}", segment.key, dir, i + 1),
                segment: segment.key.clone(), street: road.name.clone(), highway: road.highway.clone(),
                role: LaneRole::BikeOnly, painted_through_mapped: true, width, points,
                start_node, end_node, max_speed: BIKE.cruise_mps, control: ControlKind::None,
                outgoing: Some(Vec::new()), legal: Some(Vec::new()), tile: Some(tile), level: 0,
            };
            // Check the exact native patch index used by the resident controller.
            // A centreline profile alone can interpolate through a missing face.
            let mut local = source.new_network();
            local.add(NetworkBuild {
                lanes: vec![lane.clone()], continuous_lane_heading: true,
                lane_pavement_patches: vec![(0,patches.clone())],
                ..Default::default()
            });
            let measured = &local.lanes[0];
            let heights = match measure(band, &lane.points, &|mark,p| {
                let y = (self.probe)(mark,p)?;
                let actual = measured.pavement_height_at(p)?;
                ((actual-y).abs() <= 0.005).then_some(actual)
            }) {
                Ok(v) => v,
                Err(reason) => return self.reject(reason, &segment.key),
            };
            if want.contains(&tile) {
                ready.push(Prepared { lane, heights, patches: patches.clone() });
            }
        }
        self.prepared.extend(ready);
    }
}

/// Match a whole painted piece to the source segment. Never invent a second
/// direction in a single strip or take a shoulder on the opposite side.
fn select<'a>(
    axis: &[P2], bands: &[&'a PaintedBand], width: f64, offsets: &[(bool, f64)],
) -> Result<Vec<(&'a PaintedBand, Vec<P2>)>, Failure> {
    if bands.is_empty() { return Err("missing_painted_band"); }
    if !width.is_finite() || width < BIKE.width_m || offsets.is_empty() {
        return Err("invalid_facility");
    }
    let axis_arcs = geom::cumulative(axis);
    let length = *axis_arcs.last().ok_or("missing_axis")?;
    let mut matches = Vec::new();
    for &band in bands {
        if !(2..=256).contains(&band.points.len()) || !band.width.is_finite()
            || band.points.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("invalid_band");
        }
        let mut points = band.points.clone();
        let first = geom::project_arc(axis, &axis_arcs, points[0]).0;
        let last = geom::project_arc(axis, &axis_arcs, *points.last().unwrap()).0;
        if first > last { points.reverse(); }
        let span = (last - first).abs();
        if span < length * 0.5 { continue; }
        if band.width < width { return Err("paint_too_narrow"); }
        let mut previous = -1.;
        let mut side = 0.;
        for &p in &points {
            let (s, lat) = geom::project_arc(axis, &axis_arcs, p);
            let (x, z, dx, dz, _) = geom::at_arc(axis, &axis_arcs, s);
            let along = (p[0] - x) * dx + (p[1] - z) * dz;
            if s <= previous || along.abs() > 0.05 || lat.abs() <= width * 0.5
                || side * lat < 0.
            {
                return Err("ambiguous_source_alignment");
            }
            previous = s;
            side = lat;
        }
        matches.push((side, band, points));
    }
    if matches.len() != offsets.len() { return Err("missing_or_ambiguous_direction"); }
    matches.sort_by(|a,b| a.0.total_cmp(&b.0));
    let mut directions: Vec<_> = offsets.iter().enumerate().collect();
    directions.sort_by(|a,b| a.1.1.total_cmp(&b.1.1));
    let mut result = vec![None; offsets.len()];
    for ((side, band, mut points), (index, &(reverse, nominal))) in matches.into_iter().zip(directions) {
        if side * nominal <= 0. { return Err("wrong_curb_side"); }
        if reverse { points.reverse(); }
        result[index] = Some((band, points));
    }
    let result: Vec<_> = result.into_iter().flatten().collect();
    if let [(_, a), (_, b)] = result.as_slice() {
        if !separate(a, b, width) || !separate(b, a, width)
        {
            return Err("overlapping_directions");
        }
    }
    Ok(result)
}

// The minimum separation of disjoint segments is attained by an endpoint.
// Check crossings separately so opposed bands that swap sides are rejected.
fn separate(a: &[P2], b: &[P2], width: f64) -> bool {
    let orientation = |p: P2, q: P2, r: P2| {
        (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    };
    if a.iter().any(|p| geom::dist_to_polyline(b, p[0], p[1]) < width) {
        return false;
    }
    !a.windows(2).any(|x| b.windows(2).any(|y| {
        orientation(x[0], x[1], y[0]) * orientation(x[0], x[1], y[1]) < 0.
            && orientation(y[0], y[1], x[0]) * orientation(y[0], y[1], x[1]) < 0.
    }))
}

fn measure(
    band: &PaintedBand, points: &[P2], probe: &Probe<'_>,
) -> Result<Vec<[f64; 2]>, Failure> {
    let arcs = geom::cumulative(points);
    let length = *arcs.last().unwrap();
    if !length.is_finite() || length <= BIKE.length_m + 16.0 || length > 500. {
        return Err("unusable_length");
    }
    if arcs.windows(2).any(|w| w[1]-w[0] < 1e-6) { return Err("duplicate_station"); }
    let steps = (length / 0.10).ceil() as usize;
    let mut heights = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let arc = length * i as f64 / steps as f64;
        let (x, z, dx, dz, _) = geom::at_arc(points, &arcs, arc);
        let y = probe(band, [x,z]).filter(|v| v.is_finite()).ok_or("missing_band_surface")?;
        heights.push([arc, y]);
        // The inset around both ends is for the complete vehicle envelope.
        // No extrapolation into a junction or past the marked strip.
        let half = BIKE.length_m * 0.5;
        if arc < half || arc > length - half { continue; }
        let (a, b, ..) = geom::at_arc(points, &arcs, arc - half);
        let (c, d, ..) = geom::at_arc(points, &arcs, arc + half);
        let norm = (c-a).hypot(d-b);
        if norm < 1e-6 { return Err("folded_band"); }
        let (s, t) = ((c-a) / norm, (d-b) / norm);
        for along in [-half, 0., half] {
            for side in [-BIKE.width_m * 0.5, 0., BIKE.width_m * 0.5] {
                let p = [x + along*s + side*t, z + along*t - side*s];
                let h = probe(band, p).filter(|v| v.is_finite()).ok_or("unsupported_chassis")?;
                if (h-y).abs() > 0.015 { return Err("chassis_grade"); }
            }
        }
        // The lane's nominal width must also fit the painted band. This
        // check uses the local road tangent, not a guessed curb offset.
        for side in [-band.width * 0.5, band.width * 0.5] {
            let p = [x + side*dz, z - side*dx];
            if probe(band, p).filter(|v| v.is_finite()).is_none() {
                return Err("unsupported_band_edge");
            }
        }
    }
    Ok(heights)
}

/// Preserve the two diagonally split triangles of each drawn road quad.
/// A gap between mesh runs remains a gap, even if the grade looks level.
fn pavement(ribbon: &TrafficRibbon) -> Option<Arc<PavementPatch>> {
    let cols = ribbon.columns;
    if cols < 2 { return None; }
    let mut faces = Vec::new();
    for run in &ribbon.runs {
        if run.len() % cols != 0 || run.len() / cols < 2 { return None; }
        let rows = run.chunks_exact(cols);
        for (a,b) in rows.clone().zip(rows.skip(1)) {
            for k in 1..cols {
                faces.push([a[k-1], b[k-1], b[k]]);
                faces.push([a[k-1], b[k], a[k]]);
            }
        }
    }
    PavementPatch::from_drawn(&faces).map(Arc::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn band(z: f64) -> PaintedBand {
        PaintedBand { way: "a".into(), cnn: 1, run: 0, marking: 0, width: 2.2,
            points: vec![[2.,z],[40.,z]] }
    }

    #[test]
    fn a_single_marking_cannot_claim_two_opposing_lanes() {
        let axis = [[0.,0.],[42.,0.]];
        let mut a = band(5.);
        let dirs = [(false,-5.), (true,-7.2)];
        assert_eq!(select(&axis, &[&a], 2.134, &dirs).err(), Some("missing_or_ambiguous_direction"));
        a.width = 1.254;
        assert_eq!(select(&axis, &[&a], 2.134, &dirs).err(), Some("paint_too_narrow"));
        let b = band(7.2);
        assert_eq!(select(&axis, &[&b], 2.134, &[(false,5.)]).err(), Some("wrong_curb_side"));
    }

    #[test]
    fn paired_centres_follow_actual_bands_and_preserve_direction() {
        let axis = [[0.,0.],[42.,0.]];
        let a = band(5.);
        let mut b = band(7.2);
        b.points.reverse();
        let dirs = [(false,-5.), (true,-7.2)];
        let selected = select(&axis, &[&b,&a], 2.134, &dirs).unwrap();
        assert_eq!(selected[0].1, a.points);
        assert_eq!(selected[1].1, b.points);
        let c = band(6.);
        assert_eq!(select(&axis, &[&c,&a], 2.134, &dirs).err(), Some("overlapping_directions"));
        let mut crossing = band(8.);
        crossing.points[1][1] = 2.;
        assert_eq!(select(&axis, &[&crossing,&a], 2.134, &dirs).err(), Some("overlapping_directions"));
    }

    #[test]
    fn grade_and_full_chassis_are_measured_without_filling_gaps() {
        let a = band(5.);
        let ok = measure(&a, &a.points, &|_,[x,_]| Some(x * 0.01)).unwrap();
        assert_eq!(ok.first(), Some(&[0.,0.02]));
        assert_eq!(ok.last(), Some(&[38.,0.4]));
        assert_eq!(measure(&a, &a.points, &|_,[x,_]| (x < 15. || x > 16.).then_some(0.)).err(),
                   Some("unsupported_chassis"));
        assert_eq!(measure(&a, &a.points, &|_,[_,z]| (z < 5.3).then_some(0.)).err(),
                   Some("unsupported_chassis"));
        assert_eq!(measure(&a, &a.points, &|_,[x,_]| Some(x * 0.02)).err(), Some("chassis_grade"));
        assert_eq!(measure(&a, &a.points, &|_,[_,z]| (z < 6.).then_some(0.)).err(),
                   Some("unsupported_band_edge"));
    }

    #[test]
    fn only_drawn_pavement_rows_become_triangles() {
        let mut ribbon = TrafficRibbon { columns: 2, runs: vec![vec![
            [0.,1.,0.],[0.,1.,1.],[2.,1.,0.],[2.,1.,1.],
        ]] };
        assert!(pavement(&ribbon).is_some());
        ribbon.runs[0].pop();
        assert!(pavement(&ribbon).is_none());
    }
}
