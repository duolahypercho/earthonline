//! The stoop stair solver (design 7.3, 7.4). The floor is fixed: the stair
//! takes whole risers from the record at its foot to the landing at the door,
//! within the occupancy's rows, or it is held.

use crate::{P2, P3, Source};
use serde::{Deserialize, Serialize};

/// Which code family's rows apply (design 7.3): a dwelling of one or two units
/// (CRC) or any other occupancy (CBC).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Occupancy {
    Dwelling,
    Other,
}

/// Where the stair stands (design 7.3 step 4, in order of preference).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Placement {
    /// Straight out from the door toward the street.
    Straight,
    /// `inside` risers inside the door's recess, the rest straight out.
    Split { inside: u32 },
    /// Parallel to the facade inside the setback.
    Parallel,
}

/// One flight of whole risers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Flight {
    /// Centre of the bottom riser's foot line, world (x, y, z).
    pub foot: P3,
    /// Unit plan direction up the flight.
    pub dir: P2,
    pub width: f64,
    pub risers: u32,
    pub riser: f64,
    pub tread: f64,
}

impl Flight {
    /// Horizontal run: (risers - 1) treads (the top riser lands on the landing).
    pub fn run(&self) -> f64 {
        self.risers.saturating_sub(1) as f64 * self.tread
    }
    pub fn rise(&self) -> f64 {
        self.risers as f64 * self.riser
    }
}

/// A level landing: its plan polygon and top.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Landing {
    pub ring: Vec<P2>,
    pub y: f64,
    pub depth: f64,
}

/// A handrail band from the rows (34-38 in above the nosings).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Handrail {
    pub height_min: f64,
    pub height_max: f64,
}

/// The stair's foot on a sloping record (design 7.3 step 6).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FootKind {
    /// The bottom riser follows the record across the width (2025 CBC
    /// 1011.5.4.1): its height varies by `variation` metres.
    Sloped { variation: f64 },
    /// A level foot pad at the record's high corner, its exposed face tapering
    /// from 0 to `face` metres, split into `steps` equal steps where the face
    /// is over one riser.
    Pad { face: f64, steps: u32 },
}

/// One planned stair at one door.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StairPlan {
    pub edge: usize,
    pub opening: String,
    pub occupancy: Occupancy,
    pub placement: Placement,
    pub flights: Vec<Flight>,
    /// The landing at the door, then any landings between flights.
    pub landings: Vec<Landing>,
    pub handrail: Option<Handrail>,
    /// How the bottom riser meets the record at the foot (design 7.3 step 6).
    pub foot: FootKind,
    /// The stair is one solid mass with flush sides (no cheek wall: its
    /// thickness has no row and is not measured).
    pub solid_sides: bool,
    pub sources: Vec<Source>,
}

use crate::held::{Element, Held, Reason};
use crate::input::{OpeningIn, RowRef, Rows, p3, row};
use crate::survey::{FrontSurvey, Side};
use crate::tolerances::EPS_M;
use crate::walls::Guard;
use crate::yard::FrontFrame;

/// The rows a stair of one occupancy needs (design 7.3).
#[derive(Clone, Copy, Debug)]
pub struct StairRows {
    pub riser_min: f64,
    pub riser_max: f64,
    pub tread_min: f64,
    pub landing_depth: f64,
    pub flight_rise_max: f64,
    pub width_min: f64,
}

fn need(rows: &Rows, r: RowRef, sources: &mut Vec<Source>) -> Result<f64, Held> {
    sources.push(r.source());
    rows.get(r).ok_or_else(|| Held::new(Element::Stair, r.missing()))
}

impl StairRows {
    pub fn read(rows: &Rows, occ: Occupancy, sources: &mut Vec<Source>) -> Result<Self, Held> {
        let (max, tread, landing, flight, width) = match occ {
            Occupancy::Dwelling => (row::RISER_MAX_DWELLING, row::TREAD_MIN_DWELLING, row::LANDING_DEPTH_DWELLING, row::FLIGHT_RISE_MAX_DWELLING, row::WIDTH_MIN_DWELLING),
            Occupancy::Other => (row::RISER_MAX_OTHER, row::TREAD_MIN_OTHER, row::LANDING_DEPTH_OTHER, row::FLIGHT_RISE_MAX_OTHER, row::WIDTH_MIN_OTHER),
        };
        Ok(Self {
            riser_min: need(rows, row::RISER_MIN, sources)?,
            riser_max: need(rows, max, sources)?,
            tread_min: need(rows, tread, sources)?,
            landing_depth: need(rows, landing, sources)?,
            flight_rise_max: need(rows, flight, sources)?,
            width_min: need(rows, width, sources)?,
        })
    }
}

/// One door's stair problem.
pub struct StairInput<'a> {
    pub frame: &'a FrontFrame,
    pub door: &'a OpeningIn,
    /// The main floor the door opens on (its sill), world metres.
    pub y_main: f64,
    pub occupancy: Occupancy,
    pub survey: Option<&'a FrontSurvey>,
    /// The lot's width along its front (parcels), for the 2/3 share.
    pub lot_width: Option<f64>,
    /// Station ranges the stair keeps off: the front's other doors and the
    /// stairs already planned on it.
    pub keep_clear: Vec<(f64, f64)>,
}

/// Risers split into flights of at most `flight_rise_max` each (design 7.3 step 5).
pub fn flights_of(n: u32, r: f64, flight_rise_max: f64) -> Vec<u32> {
    let per = ((flight_rise_max / r + EPS_M).floor() as u32).max(1);
    let f = n.div_ceil(per).max(1);
    let base = n / f;
    let extra = n % f;
    (0..f).map(|i| base + u32::from(i < extra)).collect()
}

/// The horizontal depth a stair takes from the door: the top landing, each
/// flight's treads and the landings between flights.
pub fn depth_of(flights: &[u32], tread: f64, landing: f64) -> f64 {
    landing + flights.iter().map(|&k| k.saturating_sub(1) as f64 * tread).sum::<f64>() + flights.len().saturating_sub(1) as f64 * landing
}

/// The record under a point of the front (s along, d out from the wall line):
/// the yard inside the setback, the walk at and past the property line.
pub fn ground(frame: &FrontFrame, survey: Option<&FrontSurvey>, s: f64, d: f64) -> f64 {
    if d >= frame.setback(s) - EPS_M {
        frame.g_w(s)
    } else {
        frame.yard_y(s, d.max(0.0), survey)
    }
}

/// Where a solved stair stands, in front coordinates.
#[derive(Clone, Copy, Debug)]
struct Layout {
    placement: Placement,
    /// The landing at the door: s and d extents.
    landing: (f64, f64, f64, f64),
    /// The foot's centre (s, d) and the cross direction (ds, dd) of half the width.
    foot: (f64, f64),
    half: (f64, f64),
    /// Parallel flights run toward -s (left) or +s.
    sign: f64,
}

fn layout(si: &StairInput, sr: &StairRows, flights: &[u32], tread: f64, width: f64, prefer_left: bool) -> Result<Layout, Held> {
    let door = si.door;
    let edge = &si.frame.edge;
    let sm = 0.5 * (door.s0 + door.s1);
    let setback = si.frame.setback(sm);
    let depth = depth_of(flights, tread, sr.landing_depth);
    let (sa, sb) = (sm - 0.5 * width, sm + 0.5 * width);
    let clear = |(a, b): (f64, f64)| a >= -EPS_M && b <= edge.length() + EPS_M && !si.keep_clear.iter().any(|&(c, d)| b > c + EPS_M && a < d - EPS_M);
    if !clear((sa, sb)) {
        // the landing at the door would stand on another door's stair or opening
        return Err(Held::new(Element::Stair, Reason::NoPlacement));
    }
    // a. straight out: the landing in the door's recess as far as it goes
    let landing_in = door.recess.min(sr.landing_depth);
    if depth - landing_in <= setback + EPS_M {
        return Ok(Layout { placement: Placement::Straight, landing: (sa, sb, -landing_in, sr.landing_depth - landing_in), foot: (sm, depth - landing_in), half: (0.5 * width, 0.0), sign: 0.0 });
    }
    // b. split: the landing at the back of a recess deeper than it, the top risers inside the recess
    if door.recess > sr.landing_depth + EPS_M && depth - door.recess <= setback + EPS_M {
        let inside = (((door.recess - sr.landing_depth) / tread).ceil() as u32).clamp(1, flights.iter().sum());
        return Ok(Layout {
            placement: Placement::Split { inside },
            landing: (sa, sb, -door.recess, sr.landing_depth - door.recess),
            foot: (sm, depth - door.recess),
            half: (0.5 * width, 0.0),
            sign: 0.0,
        });
    }
    // c. parallel to the facade inside the setback, the flight against the wall
    let landing_out = (sr.landing_depth - door.recess).max(width);
    if setback + EPS_M >= landing_out {
        let run = depth - sr.landing_depth;
        let right = (sb, sb + run);
        let left = (sa - run, sa);
        let order = if prefer_left { [(left, -1.0), (right, 1.0)] } else { [(right, 1.0), (left, -1.0)] };
        if let Some(((a, b), sign)) = order.into_iter().find(|&(r, _)| clear(r)) {
            let s_foot = if sign < 0.0 { a } else { b };
            return Ok(Layout { placement: Placement::Parallel, landing: (sa, sb, -door.recess, landing_out), foot: (s_foot, 0.5 * width), half: (0.0, 0.5 * width), sign });
        }
    }
    // d. into the public frontage zone (decision 7: no recommendation, so not approved)
    if crate::switches::encroach() {
        return Err(Held::new(Element::Stair, Reason::Decision { number: 7 }));
    }
    Err(Held::new(Element::Stair, Reason::NoPlacement))
}

/// The record at the foot (design 7.3 step 6): the bottom riser follows a
/// gentle cross slope, else a level pad at the high corner.
fn foot_of(si: &StairInput, rows: &Rows, lay: &Layout, width: f64) -> (f64, FootKind) {
    let (s, d) = lay.foot;
    let g0 = ground(si.frame, si.survey, s - lay.half.0, d - lay.half.1);
    let g1 = ground(si.frame, si.survey, s + lay.half.0, d + lay.half.1);
    let variation = (g1 - g0).abs();
    match rows.get(row::BOTTOM_RISER_SLOPE) {
        Some(max) if variation <= max * width + EPS_M => (0.5 * (g0 + g1), FootKind::Sloped { variation }),
        _ => (g0.max(g1), FootKind::Pad { face: variation, steps: 1 }),
    }
}

/// Solve one door's stair (design 7.3 solver, 7.4 landing). The floor is fixed.
pub fn solve(si: &StairInput, rows: &Rows) -> Result<(StairPlan, Vec<Guard>, Vec<Held>), Held> {
    let mut sources = vec![Source::geometry("the door's main floor (levels)"), Source::geometry("the record at the stair's foot (yard)")];
    let sr = StairRows::read(rows, si.occupancy, &mut sources)?;
    let door = si.door;
    let frame = si.frame;
    let edge = frame.edge;
    let sm = 0.5 * (door.s0 + door.s1);
    // 7.4: the landing's top at the floor (drop 0, the default the dwelling row allows)
    let y_l = si.y_main;
    sources.push(Source::geometry("landing top = the floor, drop 0 (design 7.4 default)"));
    let width = (door.s1 - door.s0).max(sr.width_min);
    if let Some(lw) = si.lot_width {
        let share = need(rows, row::STAIR_WIDTH_SHARE, &mut sources)?;
        if width > share * lw + EPS_M {
            return Err(Held::new(Element::Stair, Reason::NoPlacement));
        }
    }
    if sm - 0.5 * width < -EPS_M || sm + 0.5 * width > edge.length() + EPS_M {
        return Err(Held::new(Element::Stair, Reason::NoPlacement));
    }
    // a validated measured stair at this door (design 7.3 step 2)
    let measured = si.survey.and_then(|v| v.stair.as_ref()).filter(|m| m.validated && (m.s - sm).abs() <= 0.5 * (door.s1 - door.s0) + width);
    let prefer_left = measured.is_some_and(|m| m.side == Side::Left);
    let threshold = rows.get(row::THRESHOLD_MAX).ok_or_else(|| Held::new(Element::Stair, row::THRESHOLD_MAX.missing()))?;
    let mut foot_y = frame.g_f(sm);
    let mut solved = None;
    // the foot moves to where the flight lands, which can change n: iterate to a fixed point
    for _ in 0..6 {
        let rise = y_l - foot_y;
        if rise <= threshold {
            return Err(Held::new(Element::Stair, Reason::RisersDoNotFit));
        }
        let (n, tread) = match measured {
            Some(m) => {
                let n = m.risers.max(1);
                let t = if n > 1 { m.run / (n - 1) as f64 } else { sr.tread_min };
                (n, t)
            }
            None => (((rise / sr.riser_max) - EPS_M).ceil().max(1.0) as u32, sr.tread_min),
        };
        let flights = flights_of(n, rise / n as f64, sr.flight_rise_max);
        let lay = layout(si, &sr, &flights, tread, width, prefer_left)?;
        let (y, foot) = foot_of(si, rows, &lay, width);
        let done = (y - foot_y).abs() <= EPS_M;
        foot_y = y;
        solved = Some((n, tread, flights, lay, foot));
        if done {
            break;
        }
    }
    let (n, tread, flights, lay, foot) = solved.expect("one pass");
    let rise = y_l - foot_y;
    let riser = rise / n as f64;
    let breaks = riser > sr.riser_max + EPS_M || riser + EPS_M < sr.riser_min || tread + EPS_M < sr.tread_min;
    if breaks {
        if measured.is_none() {
            return Err(Held::new(Element::Stair, Reason::RisersDoNotFit));
        }
        if !crate::switches::survey_over_rows() {
            return Err(Held::new(Element::Stair, Reason::MeasuredBreaksRows { what: format!("riser {riser:.3} m, tread {tread:.3} m") }));
        }
        sources.push(Source::Decision { number: 2 });
    }
    if let Some(m) = measured {
        sources.push(Source::survey("stair"));
        // a measured stair's risers vary as measured; the rows bound the variation
        let uni = need(rows, row::UNIFORMITY, &mut sources)?;
        if (m.rise / m.risers.max(1) as f64 - riser).abs() > uni + EPS_M && !crate::switches::survey_over_rows() {
            return Err(Held::new(Element::Stair, Reason::MeasuredBreaksRows { what: "riser uniformity".into() }));
        }
    }
    let mut held = vec![];
    let mut foot = foot;
    if let FootKind::Pad { face, .. } = foot {
        // a face over one riser is split into equal steps of at most the riser row (design 7.3 step 6)
        let steps = ((face / sr.riser_max) - EPS_M).ceil().max(1.0) as u32;
        foot = FootKind::Pad { face, steps };
        if rows.get(row::BOTTOM_RISER_SLOPE).is_none() {
            held.push(Held::new(Element::Stair, row::BOTTOM_RISER_SLOPE.missing()).on_edge(edge.index).at_opening(&door.id));
        }
    }
    // geometry in front coordinates (s, d), then world
    let at = |s: f64, d: f64| edge.at(s, d);
    let rect = |s0: f64, s1: f64, d0: f64, d1: f64| vec![at(s0, d0), at(s1, d0), at(s1, d1), at(s0, d1)];
    let u = edge.u();
    let n_out = edge.n;
    let (ls0, ls1, ld0, ld1) = lay.landing;
    let mut landings = vec![Landing { ring: rect(ls0, ls1, ld0, ld1), y: y_l, depth: sr.landing_depth }];
    let mut out_flights = vec![];
    // walk down from the landing: (s, d) of the current top nosing line's centre
    let mut y = y_l;
    match lay.placement {
        Placement::Straight | Placement::Split { .. } => {
            let mut d = ld1;
            for (i, &k) in flights.iter().enumerate() {
                let run = k.saturating_sub(1) as f64 * tread;
                y -= k as f64 * riser;
                out_flights.push(Flight { foot: p3(at(sm, d + run), y), dir: [-n_out[0], -n_out[1]], width, risers: k, riser, tread });
                d += run;
                if i + 1 < flights.len() {
                    landings.push(Landing { ring: rect(ls0, ls1, d, d + sr.landing_depth), y, depth: sr.landing_depth });
                    d += sr.landing_depth;
                }
            }
        }
        Placement::Parallel => {
            let sign = lay.sign;
            let mut s = if sign < 0.0 { ls0 } else { ls1 };
            let dc = 0.5 * width;
            for (i, &k) in flights.iter().enumerate() {
                let run = k.saturating_sub(1) as f64 * tread;
                y -= k as f64 * riser;
                out_flights.push(Flight { foot: p3(at(s + sign * run, dc), y), dir: [-sign * u[0], -sign * u[1]], width, risers: k, riser, tread });
                s += sign * run;
                if i + 1 < flights.len() {
                    let (a, b) = if sign < 0.0 { (s - sr.landing_depth, s) } else { (s, s + sr.landing_depth) };
                    landings.push(Landing { ring: rect(a, b, 0.0, width), y, depth: sr.landing_depth });
                    s += sign * sr.landing_depth;
                }
            }
        }
    }
    // handrail (design 7.3): dwellings where a flight has the row's risers; other occupancies always
    let handrail = match si.occupancy {
        Occupancy::Dwelling => match (rows.get(row::HANDRAIL_RISERS_MIN_DWELLING), rows.get(row::HANDRAIL_MIN_DWELLING), rows.get(row::HANDRAIL_MAX_DWELLING)) {
            (Some(k), Some(lo), Some(hi)) => {
                sources.push(row::HANDRAIL_RISERS_MIN_DWELLING.source());
                flights.iter().any(|&f| f as f64 + EPS_M >= k).then_some(Handrail { height_min: lo, height_max: hi })
            }
            _ => {
                held.push(Held::new(Element::Handrail, row::HANDRAIL_RISERS_MIN_DWELLING.missing()).on_edge(edge.index).at_opening(&door.id));
                None
            }
        },
        Occupancy::Other => match rows.handrail_other() {
            Some([lo, hi]) => {
                sources.push(row::HANDRAIL_OTHER.source());
                Some(Handrail { height_min: lo, height_max: hi })
            }
            None => {
                held.push(Held::new(Element::Handrail, row::HANDRAIL_OTHER.missing()).on_edge(edge.index).at_opening(&door.id));
                None
            }
        },
    };
    let guards = stair_guards(si, rows, &lay, &landings, &out_flights)?;
    let plan = StairPlan {
        edge: edge.index,
        opening: door.id.clone(),
        occupancy: si.occupancy,
        placement: lay.placement,
        flights: out_flights,
        landings,
        handrail,
        foot,
        solid_sides: true,
        sources,
    };
    Ok((plan, guards, held))
}

/// Front coordinates (s, d) of a world plan point.
fn sd(frame: &FrontFrame, p: crate::P2) -> (f64, f64) {
    let e = &frame.edge;
    let u = e.u();
    let v = [p[0] - e.a[0], p[1] - e.a[1]];
    (v[0] * u[0] + v[1] * u[1], v[0] * e.n[0] + v[1] * e.n[1])
}

/// Guards on the stair's open sides (design 7.6, gate G7): wherever a
/// walking surface stands more than the trigger above the record within the
/// row's horizontal zone out from its edge.
///
/// A stair that needs a guard whose height is held (a missing row, or a
/// dwelling's guard before decision 3 is recorded) is held itself, with the
/// guard's reason: the building keeps today's stoop, and no open side over
/// the trigger is drawn without its guard (G7). Where the trigger itself is
/// missing, any rise holds the stair.
fn stair_guards(si: &StairInput, rows: &Rows, lay: &Layout, landings: &[Landing], flights: &[Flight]) -> Result<Vec<Guard>, Held> {
    let edge = si.frame.edge;
    match crate::walls::guard_rule(rows, si.occupancy) {
        Ok(g) => Ok(guard_lines(si, g.trigger, g.zone, lay, landings, flights)
            .into_iter()
            .map(|line| Guard { edge: edge.index, line, height: g.height, opening_sphere: g.sphere, occupancy: si.occupancy, sources: g.sources.clone() })
            .collect()),
        Err(h) => {
            let need = match (rows.get(row::GUARD_DROP), rows.get(row::GUARD_ZONE)) {
                (Some(trigger), Some(zone)) => !guard_lines(si, trigger, zone, lay, landings, flights).is_empty(),
                _ => {
                    let top = landings.first().map(|l| l.y).unwrap_or(0.0);
                    let lowest = flights.last().map(|f| f.foot[1]).unwrap_or(top);
                    top - lowest > EPS_M
                }
            };
            if need { Err(Held::new(Element::Stair, h.reason)) } else { Ok(vec![]) }
        }
    }
}

/// The lines along the stair's open sides that drop more than `trigger`
/// within `zone` out from their edge (design 7.6), at their walking surface.
fn guard_lines(si: &StairInput, trigger: f64, zone: f64, lay: &Layout, landings: &[Landing], flights: &[Flight]) -> Vec<Vec<P3>> {
    let frame = si.frame;
    let edge = frame.edge;
    let mut out: Vec<Vec<P3>> = vec![];
    let drop_at = |s: f64, d: f64, y: f64, o: (f64, f64)| -> f64 {
        let a = ground(frame, si.survey, s, d);
        let b = ground(frame, si.survey, s + o.0 * zone, d + o.1 * zone);
        y - a.min(b)
    };
    // one side: points (s, d, y) along it and its outward direction; a guard over each run that drops past the trigger
    let mut side = |pts: &[(f64, f64, f64)], o: (f64, f64)| {
        // a side against the wall line (outward into the building) needs none
        if o.1 < -0.5 && pts.iter().all(|p| p.1.abs() <= EPS_M) {
            return;
        }
        let mut run: Vec<crate::P3> = vec![];
        let mut flush = |run: &mut Vec<crate::P3>| {
            if run.len() >= 2 {
                out.push(std::mem::take(run));
            }
            run.clear();
        };
        for &(s, d, y) in pts {
            if d < -EPS_M {
                // inside the recess: its walls stand there
                flush(&mut run);
                continue;
            }
            if drop_at(s, d, y, o) > trigger + EPS_M {
                run.push(p3(edge.at(s, d), y));
            } else {
                flush(&mut run);
            }
        }
        flush(&mut run);
    };
    let steps = |a: (f64, f64), b: (f64, f64)| -> Vec<(f64, f64)> {
        let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
        let k = (len / crate::tolerances::STATION_M).ceil().max(1.0) as usize;
        (0..=k).map(|i| (a.0 + (b.0 - a.0) * i as f64 / k as f64, a.1 + (b.1 - a.1) * i as f64 / k as f64)).collect()
    };
    for (i, l) in landings.iter().enumerate() {
        let c: Vec<(f64, f64)> = l.ring.iter().map(|&p| sd(frame, p)).collect();
        let (s0, s1) = (c[0].0.min(c[1].0), c[0].0.max(c[1].0));
        let (d0, d1) = (c[0].1.min(c[2].1), c[0].1.max(c[2].1));
        let lv = |pts: Vec<(f64, f64)>| pts.into_iter().map(|(s, d)| (s, d, l.y)).collect::<Vec<_>>();
        let mut sides: Vec<(Vec<(f64, f64, f64)>, (f64, f64))> = vec![];
        match lay.placement {
            Placement::Straight | Placement::Split { .. } => {
                // the s-sides; the outer and inner ends meet flights (or the door)
                sides.push((lv(steps((s0, d0), (s0, d1))), (-1.0, 0.0)));
                sides.push((lv(steps((s1, d0), (s1, d1))), (1.0, 0.0)));
                if i + 1 == landings.len() && flights.is_empty() {
                    sides.push((lv(steps((s0, d1), (s1, d1))), (0.0, 1.0)));
                }
            }
            Placement::Parallel => {
                // the outer side, and the s-side the flight does not leave from
                sides.push((lv(steps((s0, d1), (s1, d1))), (0.0, 1.0)));
                if i == 0 {
                    let (s_open, o) = if lay.sign < 0.0 { (s1, 1.0) } else { (s0, -1.0) };
                    sides.push((lv(steps((s_open, d0), (s_open, d1))), (o, 0.0)));
                }
            }
        }
        for (pts, o) in sides {
            side(&pts, o);
        }
    }
    for f in flights {
        // nosing line of each riser top on both sides
        let (fs, fd) = sd(frame, [f.foot[0], f.foot[2]]);
        let dir = (f.dir[0] * edge.u()[0] + f.dir[1] * edge.u()[1], f.dir[0] * edge.n[0] + f.dir[1] * edge.n[1]);
        let perp = (-dir.1, dir.0);
        for sgn in [-1.0, 1.0] {
            let pts: Vec<(f64, f64, f64)> = (1..=f.risers)
                .map(|j| {
                    let along = (j - 1) as f64 * f.tread;
                    (fs + dir.0 * along + perp.0 * sgn * 0.5 * f.width, fd + dir.1 * along + perp.1 * sgn * 0.5 * f.width, f.foot[1] + j as f64 * f.riser)
                })
                .collect();
            side(&pts, (perp.0 * sgn, perp.1 * sgn));
        }
    }
    out
}

/// The station range a planned stair takes along its front (landings and flights).
pub fn s_extent(plan: &StairPlan, frame: &FrontFrame) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut add = |p: crate::P2| {
        let (s, _) = sd(frame, p);
        lo = lo.min(s);
        hi = hi.max(s);
    };
    for l in &plan.landings {
        for &p in &l.ring {
            add(p);
        }
    }
    for f in &plan.flights {
        let perp = [-f.dir[1], f.dir[0]];
        for t in [0.0, f.run()] {
            for side in [-0.5, 0.5] {
                add([f.foot[0] + f.dir[0] * t + perp[0] * side * f.width, f.foot[2] + f.dir[1] * t + perp[1] * side * f.width]);
            }
        }
    }
    (lo, hi)
}
