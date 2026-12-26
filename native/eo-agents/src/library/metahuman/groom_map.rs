//! Filter verified scalp curves into a direction and coverage map for
//! unresolved fibres. No light is baked into the map. Both detail levels use
//! the same tangent frame and the same lighting as the individual fibres.
use super::{Mesh, rocketbox, valid_chart};
use crate::HeroStrandGroom;
use glam::{Vec2, Vec3, Vec3Swizzles};

fn chart(p: Vec3) -> Vec2 {
    // Azimuthal chart centred on the crown. The only singularity is under
    // the neck. There is no longitude seam through the haircut.
    let radius = p.xz().length();
    Vec2::splat(0.5) + p.xz() * (radius.atan2(p.y) * 0.155 / radius.max(1e-7))
}

#[derive(Clone, Copy, Default)]
struct Texel {
    tangent: Vec2,
    depth: f32,
    weight: f32,
    coverage: f32,
}

impl Texel {
    fn add(&mut self, axis: Vec2, depth: f32, w: f32) {
        // Weight the visible layer. A 3 mm separation is several coils of
        // fine hair; the deeper layers still contribute to the coverage.
        if depth > self.depth {
            let decay = (1. - (depth - self.depth) / 0.003).max(0.);
            self.weight *= decay;
            self.tangent *= decay;
            self.depth = depth;
        }
        let visible = w * (1. - (self.depth - depth) / 0.003).max(0.);
        self.tangent += axis * visible;
        self.weight += visible;
        self.coverage += w;
    }

    fn encode(&self) -> [f32; 4] {
        // A doubled angle makes a strand direction and its reverse
        // equivalent even after bilinear filtering and mip averaging.
        let t = self.tangent / self.weight.max(0.001);
        let density = self.coverage / (self.coverage + 2.);
        let outer = self.weight / (self.weight + 1.6);
        [0.5 + 0.5 * t.x, 0.5 + 0.5 * t.y, density, outer]
    }
}

fn deposit(pixels: &mut [Texel], side: usize, a: Vec3, b: Vec3) {
    let p = chart(a) * side as f32 - Vec2::splat(0.5);
    let q = chart(b) * side as f32 - Vec2::splat(0.5);
    let delta = q - p;
    let length = delta.length();
    if !(0.001..=side as f32 * 0.2).contains(&length) {
        return;
    }
    let tangent = delta / length;
    let axis = Vec2::new(
        tangent.x * tangent.x - tangent.y * tangent.y,
        2. * tangent.x * tangent.y,
    );
    let n = length.ceil() as usize;
    let w = length / n as f32;
    let d = a.length();
    let dd = b.length() - d;
    for i in 0..n {
        let u = (i as f32 + 0.5) / n as f32;
        let here = p + delta * u;
        let cell = here.floor();
        let x = cell.x as usize;
        let y = cell.y as usize;
        if x >= side - 1 || y >= side - 1 || cell.min_element() < 0. {
            continue;
        }
        let j = y * side + x;
        let f = here - cell;
        let z = d + dd * u;
        pixels[j].add(axis, z, w * (1. - f.x) * (1. - f.y));
        pixels[j + 1].add(axis, z, w * f.x * (1. - f.y));
        pixels[j + side].add(axis, z, w * (1. - f.x) * f.y);
        pixels[j + side + 1].add(axis, z, w * f.x * f.y);
    }
}

pub(super) fn bake(mesh: &mut Mesh, groom: &HeroStrandGroom, side: usize) -> Option<Vec<u8>> {
    let vertices = &mesh.tier.vertices;
    let mut ids = Vec::new();
    let mut remap = vec![u32::MAX; vertices.len()];
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for (i, e) in mesh.extra.iter().enumerate() {
        if matches!(e.attrs, [0xfd, _, _, 6]) {
            remap[i] = ids.len() as u32;
            ids.push(i);
            let p = Vec3::from(vertices[i].pos);
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    if ids.len() < 3 || !(256..=2048).contains(&side) || !side.is_power_of_two() {
        return None;
    }
    let centre = (lo + hi) * 0.5;
    let positions: Vec<_> = ids.iter().map(|&i| Vec3::from(vertices[i].pos)).collect();
    let normals: Vec<_> = ids
        .iter()
        .map(|&i| {
            let [x, y, z, _] = vertices[i].normal;
            Vec3::new(x as f32, y as f32, z as f32).normalize_or(Vec3::Y)
        })
        .collect();
    let uv: Vec<_> = positions
        .iter()
        .map(|&p| chart(p - centre).to_array())
        .collect();
    let packed: Vec<_> = uv
        .iter()
        .map(|v| v.map(|x| (x * 65535.).round() as u16))
        .collect();
    let mut triangles = Vec::new();
    for tri in mesh.tier.indices.chunks_exact(3) {
        let ix = [tri[0], tri[1], tri[2]].map(|v| remap[v as usize]);
        if ix == [u32::MAX; 3] {
            continue;
        }
        if ix.contains(&u32::MAX) || !valid_chart(ix.map(|j| packed[j as usize])) {
            return None;
        }
        triangles.extend_from_slice(&ix);
    }
    if triangles.is_empty() {
        return None;
    }
    let tan = rocketbox::compute_mikkt_tangents(&positions, &normals, &uv, &triangles);
    let mut pixels = vec![Texel::default(); side * side];
    let knots = groom.verts_per_strand as usize;
    for (strand, controls) in groom
        .strands
        .iter()
        .zip(groom.control_verts.chunks_exact(knots))
    {
        let index = 3 * strand.tri_idx as usize;
        let [a, b, c] =
            [0, 1, 2].map(|k| Vec3::from(vertices[mesh.tier.indices[index + k] as usize].pos));
        let root = a * strand.bary_u + b * strand.bary_v + c * (1. - strand.bary_u - strand.bary_v)
            - centre;
        let t = (b - a).normalize_or(Vec3::X);
        let n = t.cross(c - a).normalize_or(Vec3::Y);
        let bitangent = n.cross(t);
        let mut last = root;
        for &[x, y, z, _] in &controls[1..] {
            let next = root + t * x + bitangent * y + n * z;
            deposit(&mut pixels, side, last, next);
            last = next;
        }
    }
    let map = pixels.into_iter().map(|p| p.encode()).collect();
    for (k, &i) in ids.iter().enumerate() {
        mesh.extra[i].attrs[3] = 0x16;
        mesh.extra[i].hd_uv = packed[k];
        mesh.extra[i].tangent = tan[k];
    }
    Some(rocketbox::compress_hd_chain(
        map,
        side as u32,
        texpresso::Format::Bc3,
        false,
        false,
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_groom_filters_reversed_curves_without_cancelling_them() {
        let a = Vec3::new(-0.01, 0.1, 0.);
        let b = Vec3::new(0.016, 0.1, 0.);
        let mut map = vec![Texel::default(); 256 * 256];
        deposit(&mut map, 256, a, b);
        deposit(&mut map, 256, b, a);
        let v = map[128 * 256 + 128].encode();
        assert!((v[0] - 1.).abs() < 0.001 && (v[1] - 0.5).abs() < 0.001 && v[2] > 0.1);
        assert!(
            map.iter()
                .all(|p| p.encode().iter().all(|&x| (-1e-5..=1.00001).contains(&x)))
        );
        assert_eq!(map[0].encode(), [0.5, 0.5, 0., 0.]);
    }
}
