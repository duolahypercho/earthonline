//! Keep the kit's modeled reveal clear of overlapping ornamental layers.
//! The job runs after projection limits, using the actual leaf's dimensions
//! and facade axes. It cannot open a wall that has no planned entrance.
use eo_kit::pipeline::Planned;
use eo_render::scene::Vertex;
use glam::Vec3;

#[derive(Clone, Copy)]
pub(super) struct Plane {
    pub(super) origin: Vec3,
    pub(super) normal: Vec3,
}

impl Plane {
    fn distance(self, v: Vertex) -> f32 {
        (Vec3::from_array(v.pos) - self.origin).dot(self.normal)
    }
}

fn split(poly: &[Vertex], plane: Plane, inside: &mut Vec<Vertex>, outside: &mut Vec<Vertex>) {
    inside.clear();
    outside.clear();
    for (&a, &b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
        let da = plane.distance(a);
        let db = plane.distance(b);
        if da >= 0.0 {
            inside.push(a);
        } else {
            outside.push(a);
        }
        if (da >= 0.0) != (db >= 0.0) {
            let t = da / (da - db);
            let mut v = if t < 0.5 { a } else { b };
            v.pos = Vec3::from_array(a.pos)
                .lerp(Vec3::from_array(b.pos), t)
                .to_array();
            inside.push(v);
            outside.push(v);
        }
    }
}

pub(super) fn subtract<const N: usize>(
    planes: [Plane; N],
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let mut result = Vec::with_capacity(indices.len());
    let mut poly = Vec::with_capacity(8);
    let mut inside = Vec::with_capacity(8);
    let mut outside = Vec::with_capacity(8);
    for face in indices.chunks_exact(3) {
        let tri = [face[0], face[1], face[2]].map(|i| vertices[i as usize]);
        if planes
            .iter()
            .any(|p| tri.iter().all(|v| p.distance(*v) <= 0.0001))
        {
            result.extend_from_slice(face);
            continue;
        }
        poly.clear();
        poly.extend_from_slice(&tri);
        // Reject corner touches and triangles separated by a sloping
        // plane before introducing new edges into an otherwise intact wall.
        for plane in planes {
            split(&poly, plane, &mut inside, &mut outside);
            std::mem::swap(&mut inside, &mut poly);
            if poly.len() < 3 {
                break;
            }
        }
        if poly.len() < 3 {
            result.extend_from_slice(face);
            continue;
        }
        poly.clear();
        poly.extend_from_slice(&tri);
        for plane in planes {
            split(&poly, plane, &mut inside, &mut outside);
            if outside.len() >= 3 {
                let base = vertices.len() as u32;
                vertices.extend_from_slice(&outside);
                for i in 2..outside.len() as u32 {
                    let [a, b, c] =
                        [0, i - 1, i].map(|k| Vec3::from_array(outside[k as usize].pos));
                    if (b - a).cross(c - a).length_squared() > 1e-12 {
                        result.extend_from_slice(&[base, base + i - 1, base + i]);
                    }
                }
            }
            if inside.len() < 3 {
                break;
            }
            std::mem::swap(&mut inside, &mut poly);
        }
    }
    *indices = result;
}

pub(super) fn clear(plan: &Planned, vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>) {
    for leaf in &plan.plan.parts {
        let (opening, margin) = match leaf.kind.as_str() {
            "door-leaf" => (&leaf.meta["aperture"], 0.008),
            "roller-door" => (&leaf.meta["opening"], 0.06),
            _ => continue,
        };
        if !opening
            .as_str()
            .is_some_and(|id| id.starts_with("patch-entry:"))
        {
            continue;
        }
        let [ux, uz] = leaf.basis.u;
        let [nx, nz] = leaf.basis.n;
        let along = Vec3::new(ux as f32, 0.0, uz as f32);
        let outward = Vec3::new(nx as f32, 0.0, nz as f32);
        let (x, z) = leaf.basis.at(leaf.s0, leaf.w1);
        let foot = Vec3::new(x as f32, leaf.y0 as f32, z as f32);
        let size = (leaf.s1 - leaf.s0) as f32;
        let height = (leaf.y1 - leaf.y0) as f32;
        let plane = |origin, normal| Plane { origin, normal };
        // Leave the modeled jambs, leaf and threshold intact. Cut only the
        // airspace in front of the leaf, with a margin for the hinge.
        subtract(
            [
                plane(foot + outward * margin, outward),
                plane(foot + Vec3::Y * 0.025, Vec3::Y),
                plane(foot + Vec3::Y * (height - 0.025), -Vec3::Y),
                plane(foot + along * 0.02, along),
                plane(foot + along * (size - 0.02), -along),
            ],
            vertices,
            indices,
        );
    }
}
