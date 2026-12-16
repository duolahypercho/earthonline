//! Local coupe lamp inserts. Section stations in mm from the closed Blender
//! pockets, +Z forward. Keep the original covers, reflectors and turn signals.
use crate::{
    AgentVertex, tag,
    vehicles::{CookedBody, LAMP_GUIDE_LAYER as GUIDE, pack_normal_fine},
};
use anyhow::{Context, Result};
use glam::{Vec2, Vec3, vec3};

// Negative layers are untextured. The lamp branch in agents_draw uses UV0
// across a continuous diffuser, a round projector or a short diagonal cell.
const CELL: i32 = -4;
// The transparent shells sit over the emitters, including the moving lid.
// Give them a separate layer so cabin tint and lamp diffusion never mix.
pub(super) const COVER: i32 = -5;
pub(crate) fn filtered_layer(layer: i32) -> bool {
    matches!(layer, GUIDE | CELL)
}
const GROUND: f32 = 171.495;
const TAIL_Y: f32 = 715.5;

pub(super) struct Lamps {
    drl: u32,
    head: u32,
    tail: u32,
    outer: u32,
    brake: u32,
    lid: u32,
}

impl Lamps {
    pub(super) fn extract(b: &mut CookedBody) -> Result<Self> {
        let id = |name: &str| {
            b.material_names
                .iter()
                .position(|n| n == name)
                .map(|i| i as u32)
                .with_context(|| format!("missing coupe material {name}"))
        };
        let drl = id("VehicleDRL")?;
        let head = id("VehicleHeadlamp")?;
        let tail = id("VehicleTaillamp")?;
        let brake = id("VehicleBrakeLamp")?;
        let bezel = id("Headlamp | Satin bezel:chrome")?;
        let lens = id("Projector | Optical blue:glass")?;
        let backing = id("Lamp | Garnet reflector")?;
        for i in [id("Lamp | Clear polycarbonate:glass")?, id("Lamp | Ruby polycarbonate:glass")?] {
            b.materials[i as usize].layer = COVER;
        }
        let jamb = id("Crimson enamel")?;
        let seal = id("Weather seals")?;
        // The donor has a rounded support pipe molded into the reflector.
        // Recess the tray behind the flat guide, including around the corners.
        for v in &mut b.vertices {
            let mat = v.tag & 0xffff;
            // Only the fixed front return and gasket cross the lamp recess.
            // Pull their lower lip inboard behind the reflector, fading the
            // clearance out before the center latch and fender.
            if (mat == jamb || mat == seal) && v.tag >> 16 == 0 && v.pos[2] > 1.65 {
                let x = v.pos[0].abs();
                let near_lens = ((x - 0.30) / 0.11).min((0.79 - x) / 0.10).clamp(0., 1.);
                let drop = (0.71 + 0.30 * (x - 0.46) - v.pos[1]).clamp(0., 0.065);
                v.pos[2] -= near_lens * (0.020 + 0.70 * drop);
            }
            if mat == backing {
                let x = v.pos[0];
                let inward =
                    vec3(-x.signum() * ((x.abs() - 0.38) * 3.2).max(0.), 0., 1.).normalize();
                v.pos = (Vec3::from(v.pos) + 0.011 * inward).to_array();
            }
        }
        let lid = b
            .vertices
            .iter()
            .find(|v| v.tag & 0xffff == tail && v.pos[0].abs() < 0.1)
            .map(|v| v.tag >> 16)
            .filter(|&p| p >= 32 && p & 3 == 1)
            .context("missing trunk lamp joint")?;
        // Remap only the insert vertices. This also releases the old pipe
        // meshes before deriving the two cheaper bodies.
        let mut remap = Vec::with_capacity(b.vertices.len());
        let mut next = 0;
        b.vertices.retain(|v| {
            let keep = ![drl, head, tail, brake, bezel, lens].contains(&(v.tag & 0xffff));
            remap.push(if keep { next } else { u32::MAX });
            next += u32::from(keep);
            keep
        });
        for list in [&mut b.opaque, &mut b.glass] {
            for i in list.iter_mut() {
                *i = remap[*i as usize];
            }
            list.retain(|&i| i != u32::MAX);
        }
        b.triangles = ((b.opaque.len() + b.glass.len()) / 3) as u32;
        for i in [drl, head, tail, brake] {
            b.materials[i as usize].layer = if i == brake { CELL } else { GUIDE };
        }
        let outer = b.materials.len() as u32;
        let mut material = b.materials[tail as usize];
        material.layer = CELL;
        b.materials.push(material);
        b.material_names.push("Tail running cells".into());
        if !b.extensions.is_empty() {
            b.extensions.push(Default::default());
        }
        b.extension_maps.push(Vec::new());
        Ok(Self {
            drl,
            head,
            tail,
            outer,
            brake,
            lid,
        })
    }

    pub(super) fn build(&self, b: &mut CookedBody, level: usize) {
        let steps = [8, 4, 2][level];
        let mut mesh = Insert { b, side: 1. };
        // Equal height and thickness on both sides of the two lid gaps.
        let lid = [
            -510., -425., -340., -255., -170., -85., 0., 85., 170., 255., 340., 425., 510.,
        ]
        .map(|x| {
            let t: f32 = x / 510.;
            vec3(x, TAIL_Y, -2169. + t * t * (49. + 22. * t * t))
        });
        mesh.strip(tag(self.tail, self.lid), &lid, steps, 12., false);
        for side in [1., -1.] {
            mesh.side = side;
            let corner = [
                (536., -2086.),
                (591., -2061.),
                (645., -2023.),
                (695., -1979.),
                (735., -1931.),
                (771., -1877.),
                (798., -1813.),
            ]
            .map(|(x, z)| vec3(x, TAIL_Y, z));
            mesh.strip(self.tail, &corner, steps, 12., false);
            // The six outer cells run with the tail. The inner bank and
            // cells just inside the lid seams come on under braking.
            for i in 0..16 {
                let t = (i as f32 + 0.6) / 16.6;
                let p = curve(&corner, t);
                let along = (curve(&corner, t + 0.01) - curve(&corner, t - 0.01)).normalize();
                let n = Vec3::Y.cross(along);
                let c = p - Vec3::Y * (32. - 6. * t * t) - n * (5. - 6. * t);
                mesh.cell(if i >= 10 { self.outer } else { self.brake }, c, along);
            }
            for i in 0..5 {
                let x = 399. + i as f32 * 22.;
                let c = curve(&lid, 0.5 + x / 1020.) - vec3(0., 32., -6.);
                mesh.cell(tag(self.brake, self.lid), c, vec3(1., 0., 0.31).normalize());
            }
            // The last stations ease the brow into a single hooked return.
            let brow = [
                vec3(507., 513., 1987.),
                vec3(549., 528., 1956.),
                vec3(598., 542., 1918.),
                vec3(659., 554., 1868.),
                vec3(718., 565., 1819.),
                vec3(772., 573., 1767.),
                vec3(799., 575., 1736.),
                vec3(818., 575., 1716.),
                vec3(827., 573., 1706.),
                vec3(832., 569., 1701.),
                vec3(833., 563., 1702.),
                vec3(832., 554., 1713.),
                vec3(828., 546., 1734.),
                vec3(822., 540., 1750.),
            ];
            mesh.strip(self.drl, &brow, steps, 8.3, true);
            for (c, r, n) in [
                (vec3(612., 516., 1939.), 21., vec3(0.53, 0.36, 0.79)),
                (vec3(687., 528., 1885.), 23., vec3(0.60, 0.39, 0.69)),
                (vec3(761., 540., 1820.), 25., vec3(0.64, 0.43, 0.62)),
            ] {
                mesh.projector(self.head, c, r, n.normalize(), [48, 24, 12][level]);
            }
        }
        let b = mesh.b;
        b.triangles = ((b.opaque.len() + b.glass.len()) / 3) as u32;
    }
}

// Interpolate the measured stations with shared tangents at every join.
fn curve(points: &[Vec3], u: f32) -> Vec3 {
    let end = points.len() - 1;
    let t = u * end as f32;
    let i = (t as usize).min(end - 1);
    let f = t - i as f32;
    let a = points[i.saturating_sub(1)];
    let b = points[i];
    let c = points[i + 1];
    let d = points[(i + 2).min(end)];
    b + (c - a + (2. * a - 5. * b + 4. * c - d + (3. * (b - c) + d - a) * f) * f) * (0.5 * f)
}

struct Insert<'a> {
    b: &'a mut CookedBody,
    side: f32,
}

impl Insert<'_> {
    fn vertex(&mut self, tag: u32, p: Vec3, n: Vec3, uv: Vec2) {
        let mirror = vec3(self.side, 1., 1.);
        self.b.vertices.push(AgentVertex {
            pos: ((mirror * p + Vec3::Y * GROUND) * 0.001).to_array(),
            normal: pack_normal_fine(n * mirror),
            uv: uv.to_array().map(|u| (u * 65535.).round() as u16),
            tag,
            ..Default::default()
        });
    }
    fn face(&mut self, a: u32, b: u32, c: u32) {
        self.b
            .opaque
            .extend(if self.side > 0. { [a, b, c] } else { [a, c, b] });
    }

    fn strip(&mut self, tag: u32, path: &[Vec3], steps: usize, width: f32, front: bool) {
        let count = (path.len() - 1) * steps;
        for i in 0..=count {
            let t = i as f32 / count as f32;
            let p = curve(path, t);
            let tangent =
                (curve(path, (t + 0.001).min(1.)) - curve(path, (t - 0.001).max(0.))).normalize();
            let across = if front {
                vec3(0.66, 0.45, 0.64).cross(tangent).normalize()
            } else {
                -Vec3::Y
            };
            let normal = tangent.cross(across).normalize();
            let taper = if front {
                ((t * 9.).min((1. - t) * 10.)).clamp(0.12, 1.)
            } else {
                1.
            };
            let base = self.b.vertices.len() as u32;
            for v in [0., 1.] {
                self.vertex(
                    tag,
                    p + across * ((2. * v - 1.) * width * taper),
                    normal,
                    Vec2::new(t, v),
                );
            }
            if i > 0 {
                self.face(base - 2, base, base - 1);
                self.face(base - 1, base, base + 1);
            }
        }
    }

    fn cell(&mut self, tag: u32, c: Vec3, along: Vec3) {
        let base = self.b.vertices.len() as u32;
        for v in [0., 1.] {
            for u in [0., 1.] {
                let p =
                    c + along * ((u - 0.5) * 15. + (v - 0.5) * 16.) + Vec3::Y * ((v - 0.5) * 25.);
                self.vertex(tag, p, Vec3::Y.cross(along), Vec2::new(u, v));
            }
        }
        self.face(base, base + 2, base + 1);
        self.face(base + 1, base + 2, base + 3);
    }

    fn projector(&mut self, tag: u32, c: Vec3, r: f32, n: Vec3, count: u32) {
        let x = Vec3::Y.cross(n).normalize();
        let y = n.cross(x);
        let center = self.b.vertices.len() as u32;
        self.vertex(tag, c, n, Vec2::splat(0.5));
        // Domed optical glass seated inside a rolled concentric bezel.
        for (j, (radius, depth, slope)) in [
            (0.58, 2.5, 0.38),
            (0.73, 4., 0.6),
            (0.83, 3., -0.4),
            (0.91, 2., 0.1),
            (1., 6., 0.9),
        ]
        .into_iter()
        .enumerate()
        {
            if count == 12 && j != 0 {
                continue;
            }
            let radius = if count == 12 { 1. } else { radius };
            let start = self.b.vertices.len() as u32;
            for i in 0..count {
                let dir = Vec2::from_angle(std::f32::consts::TAU * i as f32 / count as f32);
                let radial = x * dir.x + y * dir.y;
                self.vertex(
                    tag,
                    c + radial * (r * radius) - n * depth,
                    (n + radial * slope).normalize(),
                    Vec2::splat(0.5) + dir * (0.5 * radius),
                );
                let a = start + i;
                let b = start + (i + 1) % count;
                if j == 0 {
                    self.face(center, a, b);
                } else {
                    self.face(a - count, a, b);
                    self.face(a - count, b, b - count);
                }
            }
        }
    }
}
