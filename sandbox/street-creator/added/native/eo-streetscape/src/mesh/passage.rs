//! Shared local geometry for paired at-grade service passages beneath buildings.
//! Positions are east, north, height in metres about the exported patch origin.
use super::{
    MeshWorld, SurfaceKind, VertexSemantics, color_for_surface, material_id_for, tile_key,
};
use glam::Vec3;
use serde::{Deserialize, Serialize};

pub type Triangle = [[f64; 3]; 3];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuildingPassage {
    pub source_way_ids: [String; 2],
    pub supports: [String; 2],
    pub axis_xy: [[f64; 2]; 2],
    pub footprint_xy: [[f64; 2]; 4],
    pub clearance_m: f64,
    pub soffit_y: f64,
    pub roof_y: f64,
    pub roadway: Vec<Triangle>,
    #[serde(default)]
    pub curb_caps: Vec<Triangle>,
    pub shell: Vec<Triangle>,
}

pub struct Face {
    pub kind: SurfaceKind,
    /// Game axes, still relative to the patch origin.
    pub positions: [[f64; 3]; 3],
    pub normal: [f32; 3],
    pub uv: [[f32; 2]; 3],
}

impl BuildingPassage {
    pub fn faces(&self) -> impl Iterator<Item = Face> + '_ {
        self.roadway
            .iter()
            .map(|tri| (SurfaceKind::Asphalt, tri))
            .chain(self.curb_caps.iter().map(|tri| (SurfaceKind::CurbTop, tri)))
            .chain(
                self.shell
                    .iter()
                    .map(|tri| (SurfaceKind::RetainingWall, tri)),
            )
            .map(|(kind, tri)| {
                let positions = tri.map(|[x, y, z]| [x, z, -y]);
                let [a, b, c] = positions.map(|p| Vec3::from_array(p.map(|v| v as f32)));
                let normal = (b - a).cross(c - a).normalize();
                let tangent = Vec3::Y.cross(normal).normalize_or_zero();
                let uv = if normal.y.abs() > 0.5 {
                    positions.map(|[x, _, z]| [x as f32, z as f32])
                } else {
                    [a, b, c].map(|p| [p.dot(tangent), p.y])
                };
                Face {
                    kind,
                    positions,
                    normal: normal.to_array(),
                    uv,
                }
            })
    }
}

impl MeshWorld {
    /// Append the same faces used by the GLB exporter. A soffit has an
    /// intentionally downward-facing normal, unlike a ground slab.
    pub fn append_building_passages(&mut self, passages: &[BuildingPassage], origin: [f64; 3]) {
        for face in passages.iter().flat_map(BuildingPassage::faces) {
            let xyz = face
                .positions
                .map(|p| std::array::from_fn::<_, 3, _>(|i| p[i] + origin[i]));
            let center = |i| (xyz[0][i] + xyz[1][i] + xyz[2][i]) / 3.;
            let key = tile_key(center(0), center(2));
            let tile = self.tiles.entry(key).or_default();
            tile.key = key;
            let base = tile.positions.len() as u32;
            for (p, uv) in xyz.into_iter().zip(face.uv) {
                tile.positions.push(p.map(|v| v as f32));
                tile.normals.push(face.normal);
                tile.colors.push(color_for_surface(face.kind));
                tile.semantics.push(VertexSemantics {
                    surface_kind: face.kind as u8,
                    material_id: material_id_for(face.kind),
                    uv,
                    ..Default::default()
                });
            }
            tile.indices.extend([base, base + 1, base + 2]);
            tile.surface_kinds.push(face.kind);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_passage_winding_and_uvs_survive_a_native_tile_round_trip() {
        let passage = BuildingPassage {
            source_way_ids: ["a".into(), "b".into()],
            supports: ["l".into(), "r".into()],
            axis_xy: [[0., 0.], [0., 2.]],
            footprint_xy: [[-1., 0.], [1., 0.], [1., 2.], [-1., 2.]],
            clearance_m: 4.5,
            soffit_y: 4.5,
            roof_y: 5.,
            roadway: vec![[[-1., 0., 0.], [1., 0., 0.], [1., 2., 0.]]],
            curb_caps: Vec::new(),
            shell: vec![
                [[-1., 0., 4.5], [1., 2., 4.5], [1., 0., 4.5]],
                [[-1., 0., 4.5], [1., 0., 4.5], [1., 0., 5.]],
            ],
        };
        let mut mesh = MeshWorld::default();
        let origin = [201., 27., -312.];
        mesh.append_building_passages(std::slice::from_ref(&passage), origin);
        let tile = mesh.tiles.values().next().unwrap();
        assert_eq!(tile.triangles(), 3);
        assert_eq!(tile.normals[0], [0., 1., 0.]);
        assert_eq!(tile.normals[3], [0., -1., 0.]);
        for (i, f) in passage.faces().enumerate() {
            let uv = f.uv.map(glam::Vec2::from_array);
            assert!((uv[1] - uv[0]).perp_dot(uv[2] - uv[0]).abs() > 0.01);
            for k in 0..3 {
                assert_eq!(
                    tile.positions[3 * i + k],
                    std::array::from_fn(|j| (f.positions[k][j] + origin[j]) as f32)
                );
            }
        }
    }
}
