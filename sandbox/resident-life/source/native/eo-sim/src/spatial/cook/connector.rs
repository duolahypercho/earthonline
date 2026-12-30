//! Join a resident's existing exterior feet to an already prepared survey.
//! Do this once before dispatch, never on a movement tick. The existing
//! route, station IDs, address evidence and dynamic obstruction map survive.
use super::{Ground, Point, Survey};
use crate::spatial::ground::Kind;
use anyhow::{Context, Result, ensure};

const REACH: f64 = 1.2;
const MAX_LINKS: usize = 6;
const MAX_TRIALS: usize = 24;
const STRIDE: f64 = 0.04;
const GRADE: f64 = 0.35;

fn floor(ground: &Ground, p: Point, radius: f64) -> Option<f64> {
    let support = ground.on_foot(p[0], p[2], radius)?;
    (support.zone == 0 && matches!(support.kind, Kind::Sidewalk | Kind::Ramp)).then_some(support.y)
}

// A moving leaf is not part of the static solids. Stay outside the
// hinge's entire sweep, even when no current latch sample is available.
fn clear(site: &Survey, a: Point, b: Point) -> bool {
    if !site.solids.clear(a, b, site.radius, site.standing) {
        return false;
    }
    site.doors.values().all(|door| {
        let dx = b[0] - a[0];
        let dz = b[2] - a[2];
        let length_sq = dx * dx + dz * dz;
        let t = if length_sq == 0. {
            0.
        } else {
            (((door.hinge[0] - a[0]) * dx + (door.hinge[2] - a[2]) * dz) / length_sq).clamp(0., 1.)
        };
        let arm = super::super::diff(door.centre, door.hinge);
        let limit = (arm + door.half[0]).hypot(door.half[2]) + site.radius;
        (a[0] + t * dx - door.hinge[0]).hypot(a[2] + t * dz - door.hinge[2]) > limit
    })
}

fn supported(site: &Survey, ground: &Ground, a: Point, b: Point, start_y: f64) -> bool {
    let distance = super::super::diff(a, b);
    if distance <= 1e-6
        || super::super::length(a, b) > REACH
        || (a[1] - b[1]).abs() > GRADE * distance
        || !clear(site, a, b)
    {
        return false;
    }
    let n = (distance / STRIDE).ceil() as usize;
    let mut previous = start_y;
    for i in 1..=n {
        let t = i as f64 / n as f64;
        let p = if i == n {
            b
        } else {
            std::array::from_fn(|k| a[k] + t * (b[k] - a[k]))
        };
        let Some(y) = floor(ground, p, site.radius) else {
            return false;
        };
        let tolerance = if i == n { 0.012 } else { 0.018 };
        if (p[1] - y).abs() > tolerance || (y - previous).abs() > GRADE * distance / n as f64 + 1e-9
        {
            return false;
        }
        previous = y;
    }
    true
}

// Empty links mean an existing vertex already matches all three components.
// A neighbouring vertex is never substituted for the requested start.
fn plan(site: &Survey, ground: &Ground, feet: Point) -> Result<(u32, Vec<u32>)> {
    ensure!(
        feet.into_iter().all(|v| v.is_finite() && v.abs() < 1e12),
        "invalid exterior feet"
    );
    let y = floor(ground, feet, site.radius).context("unmeasured exterior support")?;
    ensure!((feet[1] - y).abs() <= 0.012, "exterior height mismatch");
    ensure!(clear(site, feet, feet), "occupied exterior feet");
    let mesh = &site.mesh;
    let mut tried = Vec::with_capacity(MAX_TRIALS);
    let mut links = Vec::new();
    for _ in 0..MAX_TRIALS {
        let Some(id) = mesh.nearest(feet, REACH, |id| {
            mesh.zone(id) == 0 && mesh.has_exit(id) && !tried.contains(&id)
        }) else {
            break;
        };
        let p = mesh.point(id);
        if p == feet {
            return Ok((id, Vec::new()));
        }
        tried.push(id);
        if supported(site, ground, feet, p, y) {
            links.push(id);
            if links.len() == MAX_LINKS {
                break;
            }
        }
    }
    ensure!(!links.is_empty(), "no supported exterior connection");
    links.sort_unstable();
    Ok((u32::try_from(mesh.len())?, links))
}

/// Create an independent survey for a single dispatch. Only exact XYZ equality
/// permits reuse of a vertex; all other starts must earn their own links.
/// The caller must use the ground surveyed for this site and revision.
pub fn attach_exterior(site: &Survey, ground: &Ground, feet: Point) -> Result<(Survey, u32)> {
    let (id, links) = plan(site, ground, feet)?;
    let mesh = site.mesh.with_exterior(feet, &links)?;
    let result = Survey {
        scope: site.scope.clone(),
        revision: site.revision,
        mesh,
        spaces: site.spaces.clone(),
        cues: site.cues.clone(),
        vision_index: site.vision_index.clone(),
        doors: site.doors.clone(),
        sight: site.sight.clone(),
        solids: site.solids.clone(),
        affected: site.affected.clone(),
        entrances: site.entrances.clone(),
        public_faces: site.public_faces.clone(),
        radius: site.radius,
        standing: site.standing,
    };
    Ok((result, id))
}

/// Consuming form for a newly prepared site. Existing vision, solids and
/// spatial indexes are reused, including an exact start with no extra edges.
pub fn attach_exterior_owned(
    mut site: Survey,
    ground: &Ground,
    feet: Point,
) -> Result<(Survey, u32)> {
    let (id, links) = plan(&site, ground, feet)?;
    if !links.is_empty() {
        site.mesh.append_exterior(feet, &links)?;
    }
    Ok((site, id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        property::Scope,
        spatial::{
            ground::{Opening, Pavement, Room, Site},
            mesh::Mesh,
            perception::Occluder,
            solid::Solids,
        },
    };

    fn ground(pavement: impl Fn(f64, f64) -> Option<Pavement> + Send + Sync + 'static) -> Ground {
        Ground::from_live(
            Site {
                floor: 0.,
                sill: 0.,
                normal: [0., 1.],
                ring: vec![[-2., -3.], [2., -3.], [2., 0.], [-2., 0.]],
                opening: Opening {
                    mid: [0., -0.5],
                    mouth: [0., 0.],
                    half: [0.5, 1., 0.02],
                    orientation: 0.,
                },
                rooms: vec![Room {
                    id: "front".into(),
                    rects: vec![[
                        [-2., 0., -3.],
                        [2., 0., -3.],
                        [2., 0., -0.5],
                        [-2., 0., -0.5],
                    ]],
                }],
                walk: vec![[[-2., 0., -3.], [2., 0., -3.], [2., 0., -0.5]]],
            },
            pavement,
        )
        .unwrap()
    }
    fn flat() -> Ground {
        ground(|_, _| Pavement::from_layer(0., 3, false))
    }
    fn survey(solids: Vec<Occluder>) -> Survey {
        let mesh = Mesh::new(
            vec![[0., 0., 3.], [0.5, 0., 3.], [1., 0., 3.]],
            vec![0; 3],
            vec![[0, 1], [1, 0], [1, 2], [2, 1]],
        )
        .unwrap();
        Survey::new(
            Scope {
                map: "test".into(),
                world: 3,
                seed: 99,
            },
            7,
            mesh,
            vec![],
            vec![],
            solids.clone(),
            Solids::new(solids).unwrap(),
            vec![(0, 1, 8)],
            0.3,
            1.84,
        )
        .unwrap()
    }

    #[test]
    fn exact_and_submicrometre_starts_preserve_original_edges() {
        let site = survey(vec![]);
        let ground = flat();
        let (exact, id) = attach_exterior(&site, &ground, [0., 0., 3.]).unwrap();
        assert_eq!(id, 0);
        assert_eq!(exact.mesh.len(), 3);
        let feet = [0.0000004, 0., 3.];
        let (joined, start) = attach_exterior(&site, &ground, feet).unwrap();
        assert_eq!(joined.mesh.point(start), feet);
        assert_eq!(start, 3);
        assert_eq!(site.mesh.len(), 3);
        assert_eq!(joined.mesh.length(&[0, 1, 2]), Some(1.));
        assert_eq!(joined.affected, site.affected);
        assert_eq!(joined.revision, site.revision);
        assert!(joined.mesh.length(&[start, 0]).is_none());
        assert!(joined.mesh.length(&[start, 1]).is_some());
        assert!(joined.mesh.length(&[1, start]).is_some());
        let (owned, id) = attach_exterior_owned(site, &ground, feet).unwrap();
        assert_eq!(id, start);
        assert_eq!(owned.mesh.point(id), feet);
        assert_eq!(owned.mesh.length(&[1, id]), joined.mesh.length(&[1, start]));
    }

    #[test]
    fn cook_pins_do_not_alias_nearby_grid_samples() {
        use crate::{
            property::{Address, Witness},
            spatial::{
                Space,
                cook::{Inputs, LocalGrid},
                door::Door,
                perception::{Cue, Kind},
            },
        };
        let input = || Inputs {
            scope: Scope {
                map: "test".into(),
                world: 3,
                seed: 99,
            },
            revision: 7,
            spaces: vec![Space {
                address: Address {
                    building: "shop".into(),
                    level: Some(0),
                    room: Some("front".into()),
                    ..Default::default()
                },
                source: Witness {
                    kind: "space".into(),
                    asset: None,
                    plan: Some("test".into()),
                },
            }],
            cues: vec![Cue {
                id: 1,
                at: [0., 1., -0.5],
                kind: Kind::Entrance,
            }],
            structure: vec![],
            discoverable: vec![],
            screens: vec![],
            door: Door {
                id: 1,
                hinge: [-0.5, 0., -0.5],
                centre: [0., 1., -0.5],
                half: [0.5, 1., 0.02],
                yaw: 0.,
                swing: 1.,
                sill: 0.,
                outward: [0., 1.],
            },
            radius: 0.3,
            standing: 1.84,
            grid: LocalGrid {
                origin: [0., 3.],
                forward: [0., 1.],
                step: 0.3,
                extent: [-0.6, -0.6, 0.6, 0.6],
            },
        };
        let pin = [0.0000004, 0., 3.];
        let cooked = input().cook(&flat(), &[pin]).unwrap();
        assert_eq!(cooked.survey.mesh.point(cooked.pins[0].unwrap()), pin);
        let missing = ground(move |x, z| Pavement::from_layer(0., 3, x == pin[0] && z == pin[2]));
        let rejected = input().cook(&missing, &[pin]).unwrap();
        assert_eq!(rejected.pins[0], None);
    }

    #[test]
    fn reject_blocked_sweep_even_with_both_stances_clear() {
        let wall = Occluder {
            id: 2,
            ring: vec![[-2., 3.45], [2., 3.45]],
            y: [0., 2.],
        };
        let site = survey(vec![wall]);
        let feet = [0., 0., 3.9];
        assert!(site.solids.clear(feet, feet, site.radius, site.standing));
        assert!(site.solids.clear(
            site.mesh.point(0),
            site.mesh.point(0),
            site.radius,
            site.standing
        ));
        assert!(attach_exterior(&site, &flat(), feet).is_err());
    }

    #[test]
    fn refuse_off_ground_missing_support_and_bad_grade() {
        let site = survey(vec![]);
        assert!(attach_exterior(&site, &flat(), [0., 0.013, 3.]).is_err());
        assert!(attach_exterior(&site, &flat(), [f64::NAN, 0., 3.]).is_err());
        let hole = ground(|_, z| {
            Pavement::from_layer(0., if (z - 3.45).abs() < 0.04 { 0 } else { 3 }, false)
        });
        assert!(attach_exterior(&site, &hole, [0., 0., 3.9]).is_err());
        let bump = ground(|_, z| {
            Pavement::from_layer(if (z - 3.45).abs() < 0.04 { 0.06 } else { 0. }, 3, false)
        });
        assert!(attach_exterior(&site, &bump, [0., 0., 3.9]).is_err());
    }
}
