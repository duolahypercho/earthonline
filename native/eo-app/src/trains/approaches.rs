//! The San Francisco terminal overhead and the track to each first switch.
use super::{Cell, GpuAgent, Ground, Line, cell, facing, geo, rail};
use eo_landmarks::trains::TerminalIsland;
use glam::{DVec2, DVec3, Vec3};

fn nearby(camera: Cell, p: DVec2) -> bool {
    let (x, z) = cell(p.x, p.y);
    (x - camera.0).abs() <= 2 && (z - camera.1).abs() <= 2
}

fn at_rail(ground: &Ground, p: DVec2) -> DVec3 {
    let y = ground.y(p.x, p.y) + f64::from(geo::CALTRAIN_RAIL_HEIGHT);
    DVec3::new(p.x, y, p.y)
}

// Typical 180 ft spacing per https://www.caltrain.com/projects/electrification/construction.
// The exact pole locations aren't surveyed. Centre the run on the platform
// and fit each beam between the actual wires, including the bend at track 1.
fn supports(
    camera: Cell,
    pairs: &[[DVec2; 2]],
    ground: &Ground,
    model: u32,
    out: &mut Vec<GpuAgent>,
) {
    let length = |w: &[[DVec2; 2]]| (w[0][0].distance(w[1][0]) + w[0][1].distance(w[1][1])) * 0.5;
    let span = pairs.windows(2).map(length).sum::<f64>();
    let pitch = 180. * 0.3048;
    let bays = (span / pitch).floor();
    let mut along = (span - bays * pitch) * 0.5;
    for w in pairs.windows(2) {
        let len = length(w);
        while along < len {
            let [a, b] = [0, 1].map(|j| w[0][j].lerp(w[1][j], along / len));
            along += pitch;
            let center = (a + b) * 0.5;
            if !nearby(camera, center) {
                continue;
            }
            let across = b - a;
            out.push(GpuAgent {
                pos: ((at_rail(ground, a) + at_rail(ground, b)) * 0.5)
                    .as_vec3()
                    .to_array(),
                rot: facing(Vec3::new(-across.y as f32, 0., across.x as f32)).to_array(),
                model,
                scale: 1.,
                color: u32::MAX,
                clip: rail::GANTRY,
                steer: across.length() as f32 / (2. * geo::gantry::HALF_SPAN),
                ..Default::default()
            });
        }
        along -= len;
    }
}

fn track(camera: Cell, path: &[[f64; 2]], ground: &Ground, model: u32, out: &mut Vec<GpuAgent>) {
    let point = |i: usize| DVec2::from(path[i]) * eo_data::groundscale::scale();
    let direction = |i: usize| (point(i + 1) - point(i)).normalize();
    for i in 0..path.len() - 1 {
        let (a, b) = (point(i), point(i + 1));
        let lo = cell(a.x.min(b.x), a.y.min(b.y));
        let hi = cell(a.x.max(b.x), a.y.max(b.y));
        if lo.0 > camera.0 + 2 || lo.1 > camera.1 + 2 || hi.0 < camera.0 - 2 || hi.1 < camera.1 - 2
        {
            continue;
        }
        let axis = direction(i);
        let miter =
            |other: DVec2| (axis.perp_dot(other) / (1. + axis.dot(other)).max(0.001)) as f32;
        let count = (a.distance(b) / f64::from(geo::LENGTH)).round().max(1.) as usize;
        let sample = |n: usize| a.lerp(b, n as f64 / count as f64);
        for j in 0..count {
            if !nearby(camera, (sample(j) + sample(j + 1)) * 0.5) {
                continue;
            }
            let p = at_rail(ground, sample(j));
            let q = at_rail(ground, sample(j + 1));
            let d = (q - p).as_vec3();
            out.push(GpuAgent {
                pos: ((p + q) * 0.5).as_vec3().to_array(),
                rot: facing(d).to_array(),
                model,
                scale: 1.,
                color: u32::MAX,
                clip: rail::MODULE,
                steer: d.length() / geo::LENGTH,
                speed: if j == 0 && i > 0 {
                    miter(direction(i - 1))
                } else {
                    0.
                },
                clip_phase: if j + 1 == count && i + 2 < path.len() {
                    miter(direction(i + 1))
                } else {
                    0.
                },
                ..Default::default()
            });
        }
    }
}

pub(super) fn append(
    camera: Cell,
    islands: &[TerminalIsland],
    lines: &[Line],
    service: &Line,
    out: &mut Vec<GpuAgent>,
) {
    let k = eo_data::groundscale::scale();
    let ground = &service.ground;
    let models = service.models;
    for island in islands {
        let pairs: Vec<_> = island
            .spans
            .iter()
            .map(|p| p.map(|q| DVec2::from(q) * k))
            .collect();
        supports(camera, &pairs, ground, models.gantry, out);
        for path in &island.approaches {
            track(camera, path, ground, models.track, out);
        }
    }
    // The timetable already places the rails for tracks 5 and 6. Read
    // their two opposite alignments in the same direction from the buffers.
    let mut routes = lines.iter().filter_map(|line| {
        if line.tier() != 2 {
            return None;
        }
        let i = line
            .r
            .stops
            .iter()
            .position(|s| s.name == "San Francisco 4th & King Street")?;
        let center = line.path.d[line.r.stops[i].index];
        let span = line.span(i) * if i == 0 { 1. } else { -1. };
        Some((line, center, span))
    });
    if let (Some(a), Some(b)) = (routes.next(), routes.next()) {
        let pairs = [-1., 0., 1.].map(|t| {
            [a, b].map(|(line, center, span)| {
                let d = (center + span * t).clamp(0., *line.path.d.last().unwrap());
                DVec2::from(line.path.xz_at(d))
            })
        });
        supports(camera, &pairs, ground, models.gantry, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn train_approaches_meet_the_platforms_and_first_switches() {
        let k = eo_data::groundscale::scale();
        for island in eo_landmarks::trains::terminal_islands().unwrap() {
            let pairs: Vec<_> = island
                .spans
                .iter()
                .map(|p| p.map(|q| DVec2::from(q) * k))
                .collect();
            let center = pairs[0][0].lerp(pairs.last().unwrap()[0], 0.5);
            let mut beams = vec![];
            supports(
                cell(center.x, center.y),
                &pairs,
                &Ground::Flat,
                20,
                &mut beams,
            );
            assert!(beams.len() >= 3);
            for m in beams {
                let axis = Quat::from_array(m.rot) * Vec3::X;
                for sign in [-1., 1.] {
                    let tip = Vec3::from(m.pos) + axis * geo::gantry::HALF_SPAN * m.steer * sign;
                    let p = DVec2::new(tip.x as f64, tip.z as f64);
                    assert!(pairs.windows(2).any(|w| (0..2).any(|i| {
                        let ray = w[1][i] - w[0][i];
                        (p - w[0][i]).perp_dot(ray.normalize()).abs() < 0.002
                    })));
                }
            }
            for path in &island.approaches {
                let first = DVec2::from(path[0]) * k;
                let last = DVec2::from(*path.last().unwrap()) * k;
                let mid = first.lerp(last, 0.5);
                let mut pieces = vec![];
                track(cell(mid.x, mid.y), path, &Ground::Flat, 21, &mut pieces);
                let mut end = at_rail(&Ground::Flat, first).as_vec3();
                for piece in pieces {
                    let half =
                        Quat::from_array(piece.rot) * Vec3::Z * (piece.steer * geo::LENGTH * 0.5);
                    let c = Vec3::from(piece.pos);
                    assert!((c - half).distance(end) < 0.002);
                    end = c + half;
                }
                assert!(end.distance(at_rail(&Ground::Flat, last).as_vec3()) < 0.002);
            }
        }
    }
}
