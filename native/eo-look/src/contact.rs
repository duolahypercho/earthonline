//! (`--contact-visibility`) The near-field sky visibility at a contact, as
//! pure functions: what eo-render's rt_contact.wgsl computes with the switch
//! on, and the measured ground it is held to.
//!
//! Near a contact (a tyre on the road, a body over it, a pole's foot, a wall
//! meeting the pavement) the ground loses the part of its sky and of its
//! bounce that the object hides. The traced pass sends cosine-distributed
//! rays over the near field; with the switch each ray is hidden or open
//! (`ray_hidden`), so their mean is the share of the cosine-weighted sky left
//! by the geometry nearer than the reach. That is one more estimate of the
//! visibility the screen-space gather already estimates from what the camera
//! sees, so the two are joined by the lesser (`fold`), never multiplied: a
//! wall the gather resolves is not darkened twice, and the underside of a car,
//! which the camera cannot see, is taken by the trace.
//!
//! The reach comes from two street photographs, not from the eye
//! (`VISIBILITY_REACH_M`). The ground's sun is untouched: the occlusion target
//! scales the sky, the ambient light and the bounce only.
//!
//! The traced scene is not the drawn one everywhere, so not every hit counts
//! (`counts`): a walker is traced in one of five pre-skinned poses, never the
//! drawn one; the receiver's own vehicle or prop is traced as its LOD1 round
//! the drawn LOD0; a far level, a street strip or the terrain may lie over the
//! drawn surface (a square column round the drawn round one, a vault's chords
//! under the drawn arch), so a ray leaving such a surface through its back is
//! the receiver meeting itself. A glass receiver keeps the gather's visibility.
//! Past the reach a hit still hides its ray by the share of its own sky the
//! surface it met does not see (`ray_weight`): a car's underside, facing the
//! road, hides it whole out to `UNDER_REACH_M`; a flank, the surface the reach
//! was fitted to, hides nothing past the reach.

use std::f32::consts::PI;

/// The near field (m). The least-squares fit of `beside_wall` to the ground
/// beside two parked cars in open shade, as a share of the open shaded ground
/// 1-2 m away (decoded sRGB luminance of the photographs' own pixels):
///
/// * `G-10th-quintara-2020.jpg`, overcast, the grey car's rear flank, image
///   row 3040, box x 2850-3650, y 3000-3080, 338 px/m: 0.65 at 0.195 m, 0.78
///   at 0.34 m, 0.85 at 0.485 m, 0.89 at 0.635 m, 0.92 at 0.855 m, 0.97 at
///   1.075 m.
/// * `A-mission-3rd-2011.jpg`, building shade, the silver car's flank, image
///   row 2600, box x 380-740, y 2400-2800, about 490 px/m: 0.60 at 0.20 m,
///   0.71 at 0.245 m, 0.74 at 0.29 m, 0.80 at 0.33 m, 0.86 at 0.37 m, 0.89 at
///   0.41 m, 0.91 at 0.45 m, 0.97 at 0.49 m.
///
/// Both together fit best at 0.71 m (RMS 0.050); the first alone at 0.90 m,
/// the second alone at 0.66 m (RMS 0.040 each). A 2 m reach misses them by
/// 0.196 RMS. The photographs are camera JPEGs: their tone curves are not
/// undone, so the shares are display-referred.
pub const VISIBILITY_REACH_M: f32 = 0.7;

/// The overcast photograph's points behind `VISIBILITY_REACH_M`: (distance
/// from the body in m, ground luminance over the open shaded ground's).
pub const FLANK_OVERCAST: [(f32, f32); 6] = [(0.195, 0.65), (0.34, 0.78), (0.485, 0.85), (0.635, 0.89), (0.855, 0.92), (1.075, 0.97)];
/// The same for the photograph in building shade.
pub const FLANK_BUILDING_SHADE: [(f32, f32); 8] = [(0.20, 0.60), (0.245, 0.71), (0.29, 0.74), (0.33, 0.80), (0.37, 0.86), (0.41, 0.89), (0.45, 0.91), (0.49, 0.97)];

/// How far an underside still hides its ray (m). Under a level body `c` m over
/// the road the rays that meet nothing within a reach `R` are those under the
/// elevation asin(c / R): (c / R)^2 of the cosine-weighted sky. Photo G's road
/// under its two cars is 0.01-0.03 of the open road (`photo_check`: 0.001;
/// `the_road_under_a_body_keeps_a_few_percent`), so the truncation may leave at
/// most 0.01: R = 10 c. INFERRED: the photographed cars' floor height is not
/// measured; 0.2 m is the middle of the pass's own 0.15-0.3 m
/// (eo-render `RtContactConfig::reach_m`).
pub const UNDER_REACH_M: f32 = 2.0;

/// How far the drawn surface and its traced copy may stand apart (m): a
/// vehicle's or a prop's LOD1 round the drawn LOD0, the distance inside which
/// the pass already took a ray leaving such a stand-in for the receiver
/// leaving itself (rt_contact.wgsl `ct_hit`, `h.t < 0.12`). INFERRED (the
/// LOD1 meshes' deviation from LOD0 is not measured). The receiver's own
/// counterpart is looked for this far each side of it (`cv_receiver`).
pub const LOD_BAND_M: f32 = 0.12;

/// The receiver's own traced counterpart faces within 60 degrees of it: the
/// coarsest traced copy of a round drawn surface is a far level's square
/// column round the drawn 16-sided one (eo-structures mesh.rs `column`: 4
/// sides past level 0), up to 45 degrees off; a surface facing across the
/// receiver (the far side of a thin shell, the underside of what stands on
/// it) is not its copy.
pub const SAME_SIDE_COS: f32 = 0.5;

/// One ray's occlusion: 1 when it met geometry nearer than the reach, else 0
/// (rt_contact.wgsl `ct_trace`; `ct_hit` returns the reach for a ray that met
/// nothing).
pub fn ray_hidden(t: f32, reach: f32) -> f32 {
    if t < reach { 1.0 } else { 0.0 }
}

/// The share of its ray a counted hit hides past the reach: `facing_y` is the
/// up component of the hit surface's unit normal on the side the ray met. The
/// surface sees F = (1 + facing_y) / 2 of the sky dome. A flank (F = 1/2) is
/// what the reach was fitted to: past the reach it hides nothing (its own sky
/// and the light it sends back stand in for the sky it covers, as the
/// photographs show); an underside facing the road (F = 0) is lit by nothing
/// but the dark road and hides its ray whole; between, 1 - 2 F.
pub fn beyond_reach_weight(facing_y: f32) -> f32 {
    (-facing_y).clamp(0.0, 1.0)
}

/// One ray's share of hidden sky at its first counted hit `t` m away (none:
/// `f32::INFINITY`), on a surface whose normal on the ray's side has up
/// component `facing_y` (rt_contact.wgsl `cv_ray`): whole inside the reach,
/// `beyond_reach_weight` out to `UNDER_REACH_M`, nothing past it.
pub fn ray_weight(t: f32, reach: f32, facing_y: f32) -> f32 {
    if t < reach {
        1.0
    } else if t < UNDER_REACH_M {
        beyond_reach_weight(facing_y)
    } else {
        0.0
    }
}

/// What a ray met in the traced scene (rt_contact.wgsl `cv_surf`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Traced {
    /// The city's static geometry: `back` the ray leaving it (its outward
    /// normal along the ray), `coincident` a layer along the receiver within
    /// 0.2 m (rt_contact.wgsl `ct_coincident`).
    Static { back: bool, coincident: bool },
    /// A pre-skinned walker: one of five traced poses, never the drawn one.
    Person,
    /// A canopy proxy: the leaves are drawn, the proxy is not.
    Foliage,
    /// A vehicle's LOD1 body: `own` the receiver's own instance.
    Vehicle { own: bool, back: bool },
    /// A street prop's stand-in; `coincident` laid along the receiver.
    Prop { own: bool, back: bool, coincident: bool },
}

/// Whether a hit `t` m along the ray hides it (rt_contact.wgsl `cv_ray`). A
/// static back face is the ray leaving a traced surface that lies over the
/// drawn one: the receiver meeting its own coarser or offset copy, never an
/// occluder (an occluder in front of a surface shows it its front). A car's
/// body counts from either side past its LOD1 shell (an open floor still
/// covers the road under it), as before.
pub fn counts(hit: Traced, t: f32) -> bool {
    let shell = |back: bool| (back && t < LOD_BAND_M) || t < 0.012;
    match hit {
        Traced::Person | Traced::Foliage => false,
        Traced::Static { back, coincident } => !back && !coincident,
        Traced::Vehicle { own, back } => !own && !shell(back),
        Traced::Prop { own, back, coincident } => !own && !shell(back) && !coincident,
    }
}

/// Whether the receiver is traced at all: a glass receiver keeps the gather's
/// visibility (its light is its reflection and what is behind it, not the sky
/// over it, and the lit passes turn its visibility into a specular occlusion).
pub fn receiver_traced(glass: bool) -> bool {
    !glass
}

/// The occlusion target after the fold: (sky visibility, the factor on the
/// gathered bounce). `gathered` is the screen-space gather's visibility,
/// `traced` the near field's (rt_contact.wgsl `ct_atrous`, the last step).
pub fn fold(gathered: f32, traced: f32) -> (f32, f32) {
    let a = gathered.min(traced);
    (a, a / gathered.max(1e-4))
}

/// The share of its cosine-weighted sky a level point keeps `d` m from the
/// foot of a straight wall taller than the reach, counting only the wall
/// nearer than `reach`: the rays that meet it within the reach are those whose
/// component toward it exceeds d / reach, and their cosine-weighted measure is
/// the unit disc's segment beyond that chord over pi.
pub fn beside_wall(d: f32, reach: f32) -> f32 {
    let c = (d / reach).clamp(0.0, 1.0);
    let a = c.acos();
    1.0 - (a - a.sin() * a.cos()) / PI
}

/// The share a level point keeps under a level underside `clearance` m over
/// it, `inside` m in from the underside's one open edge: the far half-plane's
/// form factor.
pub fn under_body(inside: f32, clearance: f32) -> f32 {
    0.5 * (1.0 - inside / inside.hypot(clearance))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(reach: f32) -> f32 {
        let all = FLANK_OVERCAST.iter().chain(&FLANK_BUILDING_SHADE);
        let n = (FLANK_OVERCAST.len() + FLANK_BUILDING_SHADE.len()) as f32;
        (all.map(|&(d, v)| (beside_wall(d, reach) - v).powi(2)).sum::<f32>() / n).sqrt()
    }

    /// The reach is the photographs' fit, to the centimetre grid it is rounded on.
    #[test]
    fn the_reach_is_the_fit_of_the_two_measured_flanks() {
        let best = (30..=300).map(|i| i as f32 * 0.01).min_by(|a, b| rms(*a).total_cmp(&rms(*b))).unwrap();
        assert!((best - VISIBILITY_REACH_M).abs() <= 0.02, "the fit moved: {best} m");
        assert!(rms(VISIBILITY_REACH_M) < 0.055, "rms {}", rms(VISIBILITY_REACH_M));
        // The pass's 2 m reach and a wall with no reach both miss the photographs.
        assert!(rms(2.0) > 0.15 && rms(1e6) > 0.3);
        for &(d, v) in FLANK_OVERCAST.iter().chain(&FLANK_BUILDING_SHADE) {
            let m = beside_wall(d, VISIBILITY_REACH_M);
            assert!((m - v).abs() < 0.11, "{d} m: photo {v}, model {m}");
        }
    }

    /// A wall's foot keeps half its sky; the open ground past the reach keeps all of it.
    #[test]
    fn a_wall_hides_half_the_sky_at_its_foot_and_nothing_past_the_reach() {
        assert!((beside_wall(0.0, VISIBILITY_REACH_M) - 0.5).abs() < 1e-6);
        assert_eq!(beside_wall(VISIBILITY_REACH_M, VISIBILITY_REACH_M), 1.0);
        assert_eq!(beside_wall(3.0, VISIBILITY_REACH_M), 1.0);
        let mut last = 0.0;
        for i in 0..=70 {
            let v = beside_wall(i as f32 * 0.01, VISIBILITY_REACH_M);
            assert!(v >= last, "the dip closes with distance");
            last = v;
        }
    }

    /// The road under a car (0.2 m clearance) keeps a few percent of its sky,
    /// as the photograph's does: under the grey and the silver car of
    /// `G-10th-quintara-2020.jpg` (boxes x 3540-4240, y 2980-3040 and
    /// x 950-1750, y 3020-3090) the road is 0.01-0.03 of the open road.
    #[test]
    fn the_road_under_a_body_keeps_a_few_percent() {
        assert!(under_body(0.35, 0.2) < 0.07);
        assert!(under_body(0.75, 0.2) < 0.02);
        assert!(under_body(0.0, 0.2) == 0.5);
    }

    /// The fold keeps the lesser estimate: never darker than the darker of the
    /// two (no second darkening of what the gather resolved), the gather's own
    /// where the trace met nothing, the trace's where the camera saw nothing.
    #[test]
    fn the_fold_keeps_the_lesser_estimate_once() {
        for g in [0.1f32, 0.3, 0.55, 0.8, 1.0] {
            assert_eq!(fold(g, 1.0), (g, 1.0), "nothing traced: the target as the gather left it");
            for t in [0.0f32, 0.05, 0.3, 0.55, 0.8, 1.0] {
                let (a, b) = fold(g, t);
                assert_eq!(a, g.min(t));
                assert!(a >= g * t, "the product would be darker");
                assert!((0.0..=1.0).contains(&b));
                assert!((b * g - a).abs() < 1e-6, "the bounce keeps the open share");
            }
        }
        // A pillar the gather sees (0.69 at 0.3 m) and the trace sees (0.76): once, not 0.52.
        assert_eq!(fold(0.69, 0.76).0, 0.69);
        // The road under a car: the gather sees the bumper only (0.5), the trace the underside.
        assert!(fold(0.5, under_body(0.75, 0.2)).0 < 0.02);
    }

    #[test]
    fn a_ray_is_hidden_inside_the_reach_only() {
        assert_eq!(ray_hidden(0.2, 0.7), 1.0);
        assert_eq!(ray_hidden(0.699, 0.7), 1.0);
        assert_eq!(ray_hidden(0.7, 0.7), 0.0);
    }

    // ------------------------------------------------------------------
    // A mirror of the traced pass over boxes: rt_contact.wgsl `ct_trace`'s
    // cosine-weighted rays (`rt_cosine`), each weighed at its first counted hit
    // by the switch's rules (`counts`, `ray_weight`) or by the pass's before
    // them (`ct_hit`: every static hit but a coincident layer, a vehicle's past
    // its LOD1 shell, whole inside the reach and nothing past it).
    // ------------------------------------------------------------------

    type V3 = [f32; 3];

    /// A box: the city's static geometry, or a vehicle's body.
    #[derive(Clone, Copy)]
    struct Block {
        min: V3,
        max: V3,
        vehicle: bool,
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Rules {
        Visibility,
        Before,
    }

    const UP: V3 = [0.0, 1.0, 0.0];
    /// A sedan's body: 1.8 x 4.6 m, its floor 0.2 m over the road (`UNDER_REACH_M`), its roof
    /// 1.45 m. INFERRED: a mid-size car's envelope, not a measured model.
    const SEDAN: Block = Block { min: [-0.9, 0.2, -2.3], max: [0.9, 1.45, 2.3], vehicle: true };
    /// A sport utility's: 1.9 x 5.0 m, its rear overhang's floor 0.45 m up, its roof 1.85 m. INFERRED.
    const SUV: Block = Block { min: [-0.95, 0.45, -2.5], max: [0.95, 1.85, 2.5], vehicle: true };

    fn add(a: V3, b: V3) -> V3 {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }
    fn sub(a: V3, b: V3) -> V3 {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn scale(a: V3, s: f32) -> V3 {
        [a[0] * s, a[1] * s, a[2] * s]
    }
    fn dot(a: V3, b: V3) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn cross(a: V3, b: V3) -> V3 {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }
    fn unit(a: V3) -> V3 {
        scale(a, 1.0 / dot(a, a).sqrt())
    }

    /// The ray's entry into and exit from a box: (t, the face's outward normal) each.
    fn slabs(o: V3, d: V3, b: &Block) -> Option<[(f32, V3); 2]> {
        let (mut t0, mut t1) = (f32::NEG_INFINITY, f32::INFINITY);
        let (mut n0, mut n1) = ([0.0; 3], [0.0; 3]);
        for k in 0..3 {
            if d[k].abs() < 1e-9 {
                if o[k] < b.min[k] || o[k] > b.max[k] {
                    return None;
                }
                continue;
            }
            let (ta, tb) = ((b.min[k] - o[k]) / d[k], (b.max[k] - o[k]) / d[k]);
            // in through the min face (outward -axis) going up the axis, else the max face
            let (te, tx, side) = if ta < tb { (ta, tb, -1.0) } else { (tb, ta, 1.0) };
            let mut axis = [0.0; 3];
            if te > t0 {
                t0 = te;
                axis[k] = side;
                n0 = axis;
            }
            let mut axis = [0.0; 3];
            if tx < t1 {
                t1 = tx;
                axis[k] = -side;
                n1 = axis;
            }
        }
        (t0 <= t1).then_some([(t0, n0), (t1, n1)])
    }

    /// The traced visibility at `p` (unit normal `n`) among `blocks`.
    fn visibility(p: V3, n: V3, blocks: &[Block], rules: Rules) -> f32 {
        let reach = VISIBILITY_REACH_M;
        let far = if rules == Rules::Visibility { UNDER_REACH_M } else { reach };
        // `ct_trace`: off the surface by 4 mm, the first hit counted past 4 mm
        let (o, tmin) = (add(p, scale(n, 0.004)), 0.004);
        let a = if n[0].abs() > 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let t_ax = unit(cross(a, n));
        let b_ax = cross(n, t_ax);
        const N: usize = 160;
        let mut occ = 0.0f64;
        let mut hits: Vec<(f32, V3, bool)> = Vec::new();
        for i in 0..N {
            for j in 0..N {
                let (u0, u1) = ((i as f32 + 0.5) / N as f32, (j as f32 + 0.5) / N as f32);
                let (r, phi) = (u0.sqrt(), 2.0 * PI * u1);
                let d = unit(add(add(scale(t_ax, r * phi.cos()), scale(b_ax, r * phi.sin())), scale(n, (1.0 - u0).max(0.0).sqrt())));
                hits.clear();
                for b in blocks {
                    for (t, m) in slabs(o, d, b).into_iter().flatten() {
                        if t > tmin && t < far {
                            hits.push((t, m, b.vehicle));
                        }
                    }
                }
                hits.sort_by(|x, y| x.0.total_cmp(&y.0));
                for &(t, m, vehicle) in &hits {
                    let back = dot(m, d) > 0.0;
                    let coincident = dot(m, n).abs() > 0.9 && dot(sub(add(o, scale(d, t)), p), n) < 0.2;
                    let counted = match (rules, vehicle) {
                        (Rules::Visibility, false) => counts(Traced::Static { back, coincident }, t),
                        (Rules::Visibility, true) => counts(Traced::Vehicle { own: false, back }, t),
                        (Rules::Before, false) => !coincident,
                        (Rules::Before, true) => !(back && t < 0.12) && t >= 0.012,
                    };
                    if counted {
                        let facing_y = if back { -m[1] } else { m[1] };
                        occ += f64::from(if rules == Rules::Visibility { ray_weight(t, reach, facing_y) } else { ray_hidden(t, reach) });
                        break;
                    }
                }
            }
        }
        1.0 - (occ / (N * N) as f64) as f32
    }

    #[test]
    fn open_ground_is_untouched() {
        assert_eq!(visibility([0.0; 3], UP, &[], Rules::Visibility), 1.0);
        // the far side of a car past the underside's reach
        assert_eq!(visibility([0.9 + UNDER_REACH_M + 0.05, 0.0, 0.0], UP, &[SEDAN], Rules::Visibility), 1.0);
    }

    /// The fold's target under a car: photo G's 0.01-0.03; the two open sides' form factor.
    #[test]
    fn under_a_car_the_road_keeps_a_few_percent_of_its_sky() {
        let v = visibility([0.0; 3], UP, &[SEDAN], Rules::Visibility);
        let sides = 2.0 * under_body(0.9, 0.2) + 2.0 * under_body(2.3, 0.2);
        assert!((0.005..=0.05).contains(&v), "under the body: {v}");
        assert!((v - sides).abs() < 0.015, "traced {v}, form factor {sides}");
        // before: the reach alone leaves the rays under asin(0.2 / 0.7) open
        let before = visibility([0.0; 3], UP, &[SEDAN], Rules::Before);
        assert!(before > 0.07, "{before}");
    }

    /// Beside the car the ground recovers as the two photographs' flanks do (the fit the reach
    /// was made from), from 0.5 at the body's edge.
    #[test]
    fn beside_a_car_the_ground_recovers_as_the_photographs_do() {
        let all: Vec<(f32, f32)> = FLANK_OVERCAST.iter().chain(&FLANK_BUILDING_SHADE).copied().collect();
        let mut se = 0.0;
        for &(d, photo) in &all {
            let v = visibility([0.9 + d, 0.0, 0.0], UP, &[SEDAN], Rules::Visibility);
            assert!((v - photo).abs() < 0.12, "{d} m: photo {photo}, traced {v}");
            se += (v - photo).powi(2);
        }
        let rms = (se / all.len() as f32).sqrt();
        assert!(rms < 0.06, "rms {rms}");
        let v = visibility([1.1, 0.0, 0.0], UP, &[SEDAN], Rules::Visibility);
        assert!((0.58..=0.72).contains(&v), "0.2 m from the flank: {v}");
    }

    /// From the middle of the road under the car out past its flank: no step, no dip.
    #[test]
    fn from_under_the_body_the_ground_recovers_smoothly() {
        for car in [SEDAN, SUV] {
            let mut last = visibility([0.0; 3], UP, &[car], Rules::Visibility);
            for i in 1..=96 {
                let x = i as f32 * 0.025;
                let v = visibility([x, 0.0, 0.0], UP, &[car], Rules::Visibility);
                assert!(v + 0.01 >= last, "dips at {x} m: {last} -> {v}");
                assert!(v - last < 0.1, "steps at {x} m: {last} -> {v}");
                last = v;
            }
            assert!(last > 0.95, "{last}");
        }
    }

    /// Behind a sport utility the ground under its high rear floor no longer stays bright and
    /// then jumps (b39: 0.72-0.80 under it, 1.0 behind it): 0.3 m in from the open rear edge it
    /// sees what the edges' form factors give (the corners counted twice, so a little less).
    #[test]
    fn behind_a_high_rear_floor_the_ground_darkens_under_it() {
        let under = visibility([0.0, 0.0, 2.5 - 0.3], UP, &[SUV], Rules::Visibility);
        let before = visibility([0.0, 0.0, 2.5 - 0.3], UP, &[SUV], Rules::Before);
        let edges = under_body(0.3, 0.45) + 2.0 * under_body(0.95, 0.45) + under_body(4.7, 0.45);
        assert!(under <= edges + 0.01 && under > edges - 0.06, "0.3 m in: {under}, edges {edges}");
        assert!(before > under + 0.15, "0.3 m in: {under} (before {before})");
        let behind = visibility([0.0, 0.0, 2.5 + 0.3], UP, &[SUV], Rules::Visibility);
        assert!((0.7..=0.9).contains(&behind), "0.3 m behind: {behind}");
    }

    /// The far level's square column round the drawn round one (eo-structures `column`): the
    /// drawn surface is inside it, every ray leaves through its back and none counts. Before, the
    /// faces turned more than 25.8 degrees from the drawn surface hid it (b39's black stripe).
    #[test]
    fn a_round_column_inside_its_square_far_copy_is_not_its_own_occluder() {
        let r = 0.4;
        let square = Block { min: [-r, 0.0, -r], max: [r, 6.0, r], vehicle: false };
        for deg in [0.0f32, 15.0, 30.0, 35.0, 45.0, 60.0] {
            let a = deg.to_radians();
            let (p, n) = ([r * a.cos(), 3.0, r * a.sin()], [a.cos(), 0.0, a.sin()]);
            assert_eq!(visibility(p, n, &[square], Rules::Visibility), 1.0, "{deg} degrees");
        }
        let a = 35f32.to_radians();
        let before = visibility([r * a.cos(), 3.0, r * a.sin()], [a.cos(), 0.0, a.sin()], &[square], Rules::Before);
        assert!(before < 0.5, "{before}");
    }

    /// A tall wall beside the receiver: the photographs' fit, unchanged (a flank past the reach
    /// hides nothing).
    #[test]
    fn beside_a_wall_the_photographs_fit_is_kept() {
        for d in [0.05f32, 0.1, 0.2, 0.3, 0.5, 0.69] {
            let wall = Block { min: [d, -1.0, -60.0], max: [d + 0.5, 4.0, 60.0], vehicle: false };
            let v = visibility([0.0; 3], UP, &[wall], Rules::Visibility);
            assert!((v - beside_wall(d, VISIBILITY_REACH_M)).abs() < 0.01, "{d} m: traced {v}, fit {}", beside_wall(d, VISIBILITY_REACH_M));
        }
    }

    /// A kerb's foot, the gutter line: as before the switch's rules.
    #[test]
    fn a_kerbs_foot_darkens_as_before() {
        for d in [0.02f32, 0.1, 0.3, 0.6] {
            let kerb = Block { min: [d, -0.5, -60.0], max: [d + 3.0, 0.15, 60.0], vehicle: false };
            let v = visibility([0.0; 3], UP, &[kerb], Rules::Visibility);
            assert_eq!(v, visibility([0.0; 3], UP, &[kerb], Rules::Before), "{d} m");
            assert!(v < 1.0);
        }
    }

    #[test]
    fn walkers_the_receivers_own_body_and_back_faces_never_count() {
        assert!(!counts(Traced::Person, 0.3));
        assert!(!counts(Traced::Foliage, 0.3));
        assert!(!counts(Traced::Vehicle { own: true, back: false }, 0.3));
        assert!(!counts(Traced::Prop { own: true, back: false, coincident: false }, 0.3));
        assert!(!counts(Traced::Prop { own: false, back: false, coincident: true }, 0.3));
        assert!(!counts(Traced::Static { back: true, coincident: false }, 0.3));
        assert!(!counts(Traced::Static { back: false, coincident: true }, 0.3));
        assert!(counts(Traced::Static { back: false, coincident: false }, 0.3));
        assert!(counts(Traced::Prop { own: false, back: false, coincident: false }, 0.3));
        // another car's body from either side past its shell; inside its shell, not
        assert!(counts(Traced::Vehicle { own: false, back: false }, 0.3));
        assert!(counts(Traced::Vehicle { own: false, back: true }, 0.3));
        assert!(!counts(Traced::Vehicle { own: false, back: true }, 0.05));
        assert!(!counts(Traced::Vehicle { own: false, back: false }, 0.005));
        assert!(receiver_traced(false) && !receiver_traced(true));
        assert!(SAME_SIDE_COS > 0.0 && SAME_SIDE_COS < std::f32::consts::FRAC_1_SQRT_2, "takes the square column's 45 degrees, not the far side");
    }

    #[test]
    fn past_the_reach_an_underside_hides_its_ray_and_a_flank_does_not() {
        let r = VISIBILITY_REACH_M;
        assert_eq!(ray_weight(0.3, r, 1.0), 1.0);
        assert_eq!(ray_weight(1.2, r, -1.0), 1.0);
        assert_eq!(ray_weight(1.2, r, 0.0), 0.0);
        assert_eq!(ray_weight(1.2, r, 1.0), 0.0);
        assert!((ray_weight(1.2, r, -0.5) - 0.5).abs() < 1e-6);
        assert_eq!(ray_weight(UNDER_REACH_M, r, -1.0), 0.0);
        assert_eq!(ray_weight(f32::INFINITY, r, -1.0), 0.0);
        // the sky the truncation leaves under a 0.2 m floor: photo G's lower bound
        assert!((0.2f32 / UNDER_REACH_M).powi(2) <= 0.0101);
    }
}
