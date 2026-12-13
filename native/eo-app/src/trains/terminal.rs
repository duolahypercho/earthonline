//! The five additional Caltrain platforms on either side of service tracks
//! 5 and 6. Each module includes one running track and half of its island.
use super::{Cell, GpuAgent, Ground, PlatformFit, cell, facing, geo, rail};
use eo_landmarks::trains::TerminalIsland;
use glam::{DVec2, DVec3};

// Modules without a sign can carry two 11-bit width ratios in RGB.
// 10 in bits 23:22 distinguishes them from standard and embedded track.
// Keep alpha opaque and anim zero for the normal surface shadow pass.
const TAPER: u32 = 0xff80_0000;

pub(super) fn append(
    camera: Cell,
    islands: &[TerminalIsland],
    ground: &Ground,
    surface: u32,
    out: &mut Vec<GpuAgent>,
) {
    let k = eo_data::groundscale::scale();
    let [edge, _, width] = geo::platform(false, true);
    let hinge = edge + geo::WARNING;
    let sample = |point: DVec2| {
        let y = ground.y(point.x, point.y) + f64::from(geo::CALTRAIN_RAIL_HEIGHT);
        DVec3::new(point.x, y, point.y)
    };
    for island in islands {
        for (segment, ends) in island.spans.windows(2).enumerate() {
            let [a, b] = [ends[0], ends[1]].map(|pair| pair.map(|p| DVec2::from(p) * k));
            let lo = a[0].min(a[1]).min(b[0]).min(b[1]);
            let hi = a[0].max(a[1]).max(b[0]).max(b[1]);
            let (x, z) = cell(lo.x, lo.y);
            let (u, v) = cell(hi.x, hi.y);
            if x > camera.0 + 2 || z > camera.1 + 2 || u < camera.0 - 2 || v < camera.1 - 2 {
                continue;
            }
            for side in 0..2 {
                let start = a[side];
                let end = b[side];
                let axis = (end - start).normalize();
                let sign = if side == 0 { 1. } else { -1. };
                // Share a bisecting edge between runs on either side of
                // the surveyed bend in track 1. The second track faces back.
                let miter = |other: DVec2| {
                    let tangent = other.normalize();
                    axis.perp_dot(tangent) / (1. + axis.dot(tangent)).max(0.001)
                };
                let incoming = if segment == 0 {
                    0.
                } else {
                    let prev = DVec2::from(island.spans[segment - 1][side]) * k;
                    miter(start - prev) as f32
                };
                let outgoing = island.spans.get(segment + 2).map_or(0., |pair| {
                    let next = DVec2::from(pair[side]) * k;
                    miter(next - end) as f32
                });
                let count = (start.distance(end) / f64::from(geo::LENGTH))
                    .round()
                    .max(1.) as usize;
                // Preserve the gauge and tactile strip. Only the part of
                // the deck behind the strip follows the changing track gap.
                let fit = |i: usize| {
                    let across = (a[1] - a[0]).lerp(b[1] - b[0], i as f64 / count as f64);
                    let gap = axis.perp_dot(across).abs() as f32;
                    ((gap * 0.5 - hinge) / (width - geo::WARNING)).clamp(0.05, 1.)
                };
                let mut p = sample(start);
                for n in 0..count {
                    let t = (n + 1) as f64 / count as f64;
                    let q = sample(start.lerp(end, t));
                    let ends = [fit(n), fit(n + 1)];
                    let ratios = ends.map(|r| (r * 2047.).round() as u32);
                    let taper = if ratios[0] == ratios[1] {
                        u32::MAX
                    } else {
                        TAPER | ratios[side] | (ratios[1 - side] << 11)
                    };
                    let profile = PlatformFit {
                        hinge,
                        scale: ends[0].min(ends[1]),
                    };
                    let slopes = [
                        if n == 0 { incoming } else { 0. },
                        if n + 1 == count { outgoing } else { 0. },
                    ];
                    let delta = (q - p).as_vec3();
                    out.push(GpuAgent {
                        pos: ((p + q) * 0.5).as_vec3().to_array(),
                        rot: facing(delta * sign).to_array(),
                        model: surface,
                        scale: 1.,
                        color: taper,
                        clip: rail::MODULE | profile.bits(),
                        speed: slopes[side],
                        clip_phase: slopes[1 - side],
                        steer: delta.length() / geo::LENGTH,
                        ..Default::default()
                    });
                    p = q;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec2, Vec3};

    #[test]
    fn train_terminal_taper_closes_the_island_behind_both_warning_strips() {
        let [edge, _, width] = geo::platform(false, true);
        let islands = eo_landmarks::trains::terminal_islands().unwrap();
        let k = eo_data::groundscale::scale();
        let mut count = 0;
        for island in &islands {
            let [x, z] = island.spans[0][0];
            let mut modules = vec![];
            append(
                cell(x * k, z * k),
                std::slice::from_ref(island),
                &Ground::Flat,
                71,
                &mut modules,
            );
            let start = DVec2::from(island.spans[0][0]);
            let end = DVec2::from(island.spans.last().unwrap()[0]);
            let along = (end - start).normalize().as_vec2();
            let across = Vec2::new(along.y, -along.x);
            let mut edges = [vec![], vec![]];
            for m in modules {
                assert_eq!(m.anim, 0., "the roof must cast a daytime shadow");
                assert_eq!(m.color >> 24, 255);
                let rotation = Quat::from_array(m.rot);
                let hinge = ((m.clip >> 9) & 4095) as f32 * 0.001;
                let tapered = m.color & 0xffc0_0000 == TAPER;
                if tapered {
                    count += 1;
                }
                // Decode the two transformed back corners as in agents_common.
                // Measure the gap in plan in a frame shared by both tracks.
                let mut corners = [0, 1].map(|i| {
                    let ratio = if tapered {
                        (m.color >> (i * 11)) & 2047
                    } else {
                        m.clip >> 21
                    };
                    let d = if m.clip >> 21 == 0 {
                        edge + width
                    } else {
                        hinge + (edge + width - hinge) * ratio as f32 / 2047.
                    };
                    let z = if i == 0 {
                        -geo::LENGTH * 0.5 * m.steer + d * m.speed
                    } else {
                        geo::LENGTH * 0.5 * m.steer + d * m.clip_phase
                    };
                    let p = Vec3::from(m.pos) + rotation * Vec3::new(d, 0., z);
                    let q = Vec2::new(p.x, p.z) - (start * k).as_vec2();
                    Vec2::new(q.dot(along), q.dot(across))
                });
                let reverse = corners[1].x < corners[0].x;
                if reverse {
                    corners.reverse();
                }
                edges[usize::from(reverse)].push(corners);
            }
            let mut measured = 0.;
            for [a, b] in &edges[0] {
                for [p, q] in &edges[1] {
                    let lo = a.x.max(p.x);
                    let hi = b.x.min(q.x);
                    if hi <= lo {
                        continue;
                    }
                    measured += hi - lo;
                    for t in [lo, hi] {
                        let u = a.y + (b.y - a.y) * (t - a.x) / (b.x - a.x);
                        let v = p.y + (q.y - p.y) * (t - p.x) / (q.x - p.x);
                        assert!(
                            (u - v).abs() < 0.025,
                            "platform {:?} at {t} m has gap {} m",
                            island.numbers,
                            v - u
                        );
                    }
                }
            }
            assert!(measured > 170., "both platform sides must run to the leads");
        }
        assert!(count > 0);
    }

    #[test]
    fn train_terminal_reaches_every_buffer_and_keeps_the_service_pair_free() {
        let islands = eo_landmarks::trains::terminal_islands().unwrap();
        let mut out = vec![];
        append((0, 0), &islands, &Ground::Flat, 71, &mut out);
        assert!(out.is_empty());
        let k = eo_data::groundscale::scale();
        append(
            cell(2080. * k, 238. * k),
            &islands,
            &Ground::Flat,
            71,
            &mut out,
        );
        let mut numbers = vec![];
        for island in &islands {
            for side in 0..2 {
                let [x, z] = island.spans[0][side];
                let buffer = Vec3::new((x * k) as f32, geo::CALTRAIN_RAIL_HEIGHT, (z * k) as f32);
                let sign = if side == 0 { 1. } else { -1. };
                let mate = Vec3::new(
                    (island.spans[0][1 - side][0] * k) as f32,
                    buffer.y,
                    (island.spans[0][1 - side][1] * k) as f32,
                );
                let count = out
                    .iter()
                    .filter(|a| {
                        let rot = Quat::from_array(a.rot);
                        let head = Vec3::from(a.pos)
                            - rot * Vec3::Z * (sign * geo::LENGTH * 0.5 * a.steer);
                        head.distance(buffer) < 0.001 && (rot * Vec3::X).dot(mate - buffer) > 0.
                    })
                    .count();
                assert_eq!(count, 1);
                numbers.push(island.numbers[side]);
            }
        }
        assert_eq!(numbers, [1, 2, 3, 4, 7, 8, 9, 10, 11, 12]);
        assert!(
            out.iter()
                .all(|a| a.model == 71 && a.steer > 0. && a.steer <= 1.5)
        );
    }
}
