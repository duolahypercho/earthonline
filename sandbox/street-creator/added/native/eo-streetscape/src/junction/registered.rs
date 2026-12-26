//! A complete, surveyed ring can include a crossing shared by two legs.
//! Join it to the existing approach trims before computing sidewalks,
//! heights or traffic. Partial rings keep the ordinary inferred junction.
use super::*;
use crate::geom2d as g;
use crate::ingest::SourceNetwork;
use anyhow::{Context, ensure};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JunctionSurvey {
    pub cluster: u64,
    pub arms: Vec<Arm>,
    pub crossings: Vec<Crossing>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub islands: Vec<Refuge>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Refuge {
    pub blockface: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joins: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trace: Vec<u64>,
    pub outline: Vec<P2>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Arm {
    pub corridor: u64,
    pub extension_m: f64,
    /// Kerb from the right edge of this arm to the next arm's left edge.
    pub corner: Vec<P2>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Crossing {
    pub way: String,
    pub corridor: u64,
    pub blockfaces: [u64; 2],
    pub kerbs: [P2; 2],
    pub walk_normals: [P2; 2],
}

impl Crossing {
    pub(crate) fn station(&self, mouth: &LegMouth, width: f64) -> (P2, P2, P2, f64) {
        let [a, b] = self.kerbs;
        let normal = right_normal(normalize(sub(b, a)));
        let out = if dot(normal, mouth.out_dir) > 0. {
            normal
        } else {
            scale(normal, -1.)
        };
        let center = scale(add(a, b), 0.5);
        let axis = scale(add(mouth.left_pt, mouth.right_pt), 0.5);
        (
            a,
            b,
            out,
            dot(sub(center, axis), mouth.out_dir) - width * 0.5,
        )
    }

    /// A stop line is on the arrival side of the stripe. Preserve the
    /// surveyed width of a shared fork, but cover only actual inbound lanes.
    pub(crate) fn stop_line(
        &self,
        m: &LegMouth,
        s: &CorridorSection,
        setback: f64,
    ) -> Option<[P2; 2]> {
        let incoming = if m.at_start { -1 } else { 1 };
        let [p, q] = self.kerbs;
        let u = normalize(sub(q, p));
        let out = self.station(m, 0.).2;
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        let offset = |x| {
            if m.at_start {
                s.carriage_left_m + x
            } else {
                s.carriage_right_m - x
            }
        };
        for k in s
            .strips
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane() && s.direction == incoming)
        {
            for v in [k.u_lo, k.u_hi] {
                low = low.min(offset(v));
                high = high.max(offset(v));
            }
        }
        let room = dist(p, q);
        if high > room {
            low -= high - room;
            high = room;
        }
        low = low.max(0.) + 0.12;
        high -= 0.20;
        if high - low < 0.8 {
            return None;
        }
        let start = add(p, scale(out, setback));
        Some([add(start, scale(u, low)), add(start, scale(u, high))])
    }
}

fn shorten(m: &mut LegMouth, c: &mut TrimmedCorridor, ds: f64) -> Result<()> {
    ensure!(ds.is_finite() && ds >= 0., "invalid mouth adjustment");
    if ds < 1e-6 {
        return Ok(());
    }
    ensure!(
        !c.seam_clipped && c.extra_carriageway_polygons.is_empty(),
        "cannot extend a split seam"
    );
    // A crossing may absorb part of a straight approach only. Never skip
    // a surveyed bend or an upstream taper station.
    let v = scale(m.out_dir, ds);
    for line in [
        &mut c.centerline,
        &mut c.left_kerb_edge,
        &mut c.right_kerb_edge,
    ] {
        ensure!(line.len() >= 2, "missing approach edge");
        let (a, b) = if m.at_start {
            (0, 1)
        } else {
            (line.len() - 1, line.len() - 2)
        };
        let t = sub(line[b], line[a]);
        ensure!(
            dot(t, m.out_dir) > ds + 0.50 && dot(normalize(t), m.out_dir) > 0.9999,
            "crossing beyond straight approach"
        );
        line[a] = add(line[a], v);
    }
    m.trim_m += ds;
    m.left_pt = add(m.left_pt, v);
    m.right_pt = add(m.right_pt, v);
    if m.at_start {
        c.trim_start_m += ds;
        c.start_mouth = [m.left_pt, m.right_pt];
    } else {
        c.trim_end_m += ds;
        c.end_mouth = [m.right_pt, m.left_pt];
    }
    c.carriageway_polygon = c
        .left_kerb_edge
        .iter()
        .chain(c.right_kerb_edge.iter().rev())
        .copied()
        .collect();
    ensure_positive_winding(&mut c.carriageway_polygon);
    Ok(())
}

pub(crate) fn apply(
    src: &SourceNetwork,
    net: &CleanedNetwork,
    layout: &mut JunctionLayout,
    rb: &Rulebook,
) -> Result<()> {
    if src.junction_surveys.is_empty() {
        return Ok(());
    }
    let width = rb.curb_ramp_width()?;
    let run =
        (rb.curb_height()? / rb.curb_ramp_slope()?.max(0.01)).max(rb.detectable_warning_depth()?);
    let mut registered = HashSet::new();
    for survey in &src.junction_surveys {
        ensure!(registered.insert(survey.cluster), "duplicate kerb survey");
        let Some(j) = layout
            .junctions
            .iter_mut()
            .find(|j| j.cluster_id == survey.cluster)
        else {
            continue;
        };
        let n = j.leg_mouths.len();
        ensure!(
            j.level_id == 0
                && net.clusters[j.cluster_idx].signalized
                && j.holes.is_empty()
                && j.splitter_islands.is_empty()
                && j.corner_refuge_islands.is_empty()
                && n == survey.arms.len()
                && n == j.corner_fillets.len()
                && n >= 3,
            "junction and survey disagree"
        );
        let mut by_id = HashMap::new();
        for (m, arm) in j.leg_mouths.iter_mut().zip(&survey.arms) {
            let i = m.corridor_idx;
            ensure!(
                net.corridors[i].id == arm.corridor && by_id.insert(arm.corridor, i).is_none(),
                "survey arm mismatch"
            );
            shorten(m, &mut layout.trimmed_corridors[i], arm.extension_m)?;
        }
        let mut ring = Vec::new();
        for (k, arm) in survey.arms.iter().enumerate() {
            let a = &j.leg_mouths[k];
            let b = &j.leg_mouths[(k + 1) % n];
            let mut arc = arm.corner.clone();
            ensure!(
                arc.len() >= 2
                    && arc.iter().all(|&p| dist(p, j.center) < 100.)
                    && dist(arc[0], a.right_pt) < 0.002
                    && dist(*arc.last().unwrap(), b.left_pt) < 0.002,
                "survey corner does not meet both kerbs"
            );
            arc[0] = a.right_pt;
            *arc.last_mut().unwrap() = b.left_pt;
            ring.push(a.left_pt);
            ring.extend_from_slice(&arc[..arc.len() - 1]);
            j.corner_fillets[k].kerb_points = arc;
        }
        ensure!(
            g::point_in_polygon(j.center, &ring) && g::polygon_area(&ring) > 1.,
            "inverted survey"
        );
        let mut edges = ring.clone();
        edges.push(ring[0]);
        for (i, a) in edges.windows(2).enumerate() {
            ensure!(
                dist(a[0], a[1]) > 0.0001
                    && !edges
                        .windows(2)
                        .skip(i + 2)
                        .any(|b| g::segments_strictly_cross(a[0], a[1], b[0], b[1], 1e-8)),
                "crossed survey edges"
            );
        }
        ensure_positive_winding(&mut ring);
        let mut ramps = Vec::new();
        let mut seen = HashSet::new();
        ensure!(survey.crossings.len() >= 3, "open crossing group");
        for band in &survey.crossings {
            let &ci = by_id
                .get(&band.corridor)
                .context("unconnected survey crossing")?;
            ensure!(
                seen.insert(ci)
                    && !band.way.is_empty()
                    && !band.blockfaces.contains(&0)
                    && dist(band.kerbs[0], band.kerbs[1]) >= 2.,
                "invalid survey crossing"
            );
            for k in 0..2 {
                let pt = band.kerbs[k];
                let out = band.walk_normals[k];
                ensure!(
                    dot(out, out).is_finite() && (dot(out, out) - 1.).abs() < 0.0001,
                    "invalid kerb normal"
                );
                let side = if k == 0 { -1i8 } else { 1i8 };
                let dir = right_normal(out);
                let a = sub(pt, scale(dir, width * 0.5));
                let b = add(pt, scale(dir, width * 0.5));
                ensure!(
                    [a, pt, b].iter().all(|&v| edges
                        .windows(2)
                        .any(|s| g::project_point_to_segment(v, s[0], s[1]).2 < 0.002)),
                    "ramp mouth misses surveyed kerb"
                );
                let mut polygon = vec![a, b, add(b, scale(out, run)), add(a, scale(out, run))];
                ensure_positive_winding(&mut polygon);
                ensure!(
                    g::poly_overlap_area(&polygon, &ring) < 0.003
                        && ramps.iter().all(|r: &CurbRampSpec| g::poly_overlap_area(
                            &polygon, &r.polygon
                        ) < 0.003),
                    "overlapping surveyed ramps"
                );
                ramps.push(CurbRampSpec {
                    id: crate::stable_id("ramp", &format!("{}:{}:{}", j.cluster_id, ci, side)),
                    cluster_id: j.cluster_id,
                    corridor_idx: ci,
                    level_id: j.level_id,
                    side,
                    kerb_point: pt,
                    outward_normal: out,
                    width_m: width,
                    run_m: run,
                    polygon,
                });
            }
        }
        let hw = rb.crosswalk_min_width()? * 0.5;
        let mut joined = HashSet::new();
        for z in &survey.islands {
            // An island may touch the boundary only where a registered
            // raised median continues across that exact mouth.
            let mut ends = Vec::new();
            if let Some(corridor) = z.joins {
                let &ci = by_id.get(&corridor).context("unknown divider arm")?;
                let m = j.leg_mouths.iter().find(|m| m.corridor_idx == ci).unwrap();
                let obs = src.curb_profiles.get(&corridor).and_then(|p| p.divider.as_ref())
                    .context("unmeasured divider join")?;
                let [left, lo, hi, right] = obs.offsets_m;
                ensure!(joined.insert(ci) && z.trace.contains(&z.blockface)
                    && obs.blockfaces[1..3].iter().all(|k| z.trace.contains(k))
                    && (right - left - dist(m.left_pt,m.right_pt)).abs() < 0.002
                    && (net.corridors[ci].divided_median_m - (hi-lo)).abs() < 0.001,
                    "unmatched divider traces");
                let (a,b) = if m.at_start {(m.left_pt,m.right_pt)} else {(m.right_pt,m.left_pt)};
                let u = normalize(sub(b,a));
                ends.extend([lo,hi].map(|s| add(a,scale(u,s-left))));
                ensure!(!z.outline.is_empty() && z.outline.iter().zip(z.outline.iter().cycle().skip(1))
                    .any(|(&a,&b)| (dist(a,ends[0])<0.001 && dist(b,ends[1])<0.001)
                                  || (dist(a,ends[1])<0.001 && dist(b,ends[0])<0.001)),
                    "divider cap has no matching seam");
            }
            ensure!(
                z.blockface != 0
                    && z.outline.len() >= 3
                    && z.outline.iter().all(|p| g::point_in_polygon(*p, &ring)
                        || ends.iter().any(|&q|dist(*p,q)<0.001)),
                "detached refuge"
            );
            let mut outline = z.outline.clone();
            ensure_positive_winding(&mut outline);
            let area = g::polygon_area(&outline);
            ensure!(
                area > 0.
                    && (g::poly_overlap_area(&outline, &ring) - area).abs() < 0.005
                    && j.splitter_islands
                        .iter()
                        .all(|p| g::poly_overlap_area(p, &outline) < 0.001),
                "invalid refuge overlap"
            );
            for c in &survey.crossings {
                let [a, b] = c.kerbs;
                let r = scale(normalize(right_normal(sub(a, b))), hw);
                let mut clear = vec![sub(a, r), sub(b, r), add(b, r), add(a, r)];
                ensure_positive_winding(&mut clear);
                ensure!(
                    g::poly_overlap_area(&outline, &clear) < 0.001,
                    "refuge blocks accessible route"
                );
            }
            j.splitter_islands.push(outline);
        }
        j.curb_ramps = ramps;
        j.polygon = ring;
    }
    Ok(())
}

/// A map may split the same boulevard at a lane change. If both median
/// edges are the same surveyed blockfaces on the adjoining sections and
/// no crossing breaks the island, carry its full curb height over the seam.
pub(crate) fn continuous_dividers(
    src: &SourceNetwork,
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    layout: &mut JunctionLayout,
) -> Result<()> {
    for j in &mut layout.junctions {
        if j.level_id != 0 || j.kind != crate::network::JunctionKind::ThroughJoint
            || j.leg_mouths.len()!=2 || !j.curb_ramps.is_empty() || !j.holes.is_empty()
            || !j.splitter_islands.is_empty() || !j.corner_refuge_islands.is_empty()
        {continue;}
        let ends=|m:&LegMouth|->Option<([u64;2],[P2;2])>{
            let i=m.corridor_idx;
            let c=&net.corridors[i];
            let s=&sections[i];
            let tc=&layout.trimmed_corridors[i];
            let record=src.curb_profiles.get(&c.id)?;
            let obs=record.divider.as_ref()?;
            let [left,lo,hi,right]=obs.offsets_m;
            let strip=s.strips.iter().find(|t|t.kind==crate::section::StripKind::Median)?;
            if !s.has_kerb || (s.carriage_left_m+left).abs()>0.002 || (s.carriage_right_m-right).abs()>0.002
                || (strip.u_lo-lo).abs()>0.002 || (strip.u_hi-hi).abs()>0.002 {return None;}
            let station=if m.at_start {tc.trim_start_m} else {c.length()-tc.trim_end_m};
            let hl=s.carriageway_half_left_at(station)*tc.left_scale;
            let hr=s.carriageway_half_right_at(station)*tc.right_scale;
            let axis=normalize(sub(m.right_pt,m.left_pt));
            let mut ends=[lo,hi].map(|u|{
                let q=s.map_strip_u_at(u,station,tc.left_scale,tc.right_scale);
                add(m.left_pt,scale(axis,if m.at_start {hl+q} else {hr-q}))
            });
            if !m.at_start {ends.reverse();}
            let mut ids=[obs.blockfaces[1],obs.blockfaces[2]];
            ids.sort();
            Some((ids,ends))
        };
        let (Some((aids,a)),Some((bids,b)))=(ends(&j.leg_mouths[0]),ends(&j.leg_mouths[1])) else {continue;};
        if aids!=bids || dot(j.leg_mouths[0].out_dir,j.leg_mouths[1].out_dir)>-0.98 {continue;}
        let mut bridge = vec![a[0],a[1],b[0],b[1]];
        if g::segments_strictly_cross(a[0],b[1],a[1],b[0],1e-7) {continue;}
        ensure_positive_winding(&mut bridge);
        let area=g::polygon_area(&bridge);
        if area>0.05 && (g::poly_overlap_area(&bridge,&j.polygon)-area).abs()<0.003 {
            j.splitter_islands.push(bridge);
        }
    }
    Ok(())
}
