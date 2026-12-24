//! (`--car-body-shape`) Where a drawn body's cabin is, for the physics: measured on the mesh, so
//! any car in the library has one of its own.
use crate::library::Library;
use crate::{CLASS_VEHICLE, WHEEL_NONE};

/// The part of a body above the foot of its side glass, in metres from the road datum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cabin {
    pub foot_y: f32,
    pub roof_y: f32,
    /// Its ends (tail, nose) and half width, at the foot and at the roof.
    pub foot: [f32; 3],
    pub roof: [f32; 3],
    /// How high the front edge of the bonnet is: where a straight edge that leans back by
    /// [`EDGE_LEAN_DEG`] first touches the middle of the front, as UN R127 finds it.
    pub nose_y: f32,
}

/// The straight edge: its lean from the vertical, and the heights it spans, 1 m long from 0.6 m up.
const EDGE_LEAN_DEG: f32 = 50.0;
const EDGE_M: [f32; 2] = [0.6, 1.243];

/// Vertices this near the top are the roof's.
const ROOF_M: f32 = 0.1;

fn quantile(v: &mut [f32], p: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f32 * p).round() as usize]
}

impl Library {
    /// The cabin of `model` drawn at `scale`. None for a body cooked without its contact words
    /// (`vehicles::contact_words`, `--car-materials`) or without a roof.
    pub fn vehicle_cabin(&self, model: u32, scale: f32) -> Option<Cabin> {
        let m = self.models.get(model as usize).filter(|m| m.class == CLASS_VEHICLE && m.pad != [0; 4])?;
        let pair = |w: u32| [w as u16 as i16, (w >> 16) as u16 as i16].map(|v| f32::from(v) / 1000.0);
        let ([belt, half_width], [tail, nose], top) = (pair(m.pad[2]), pair(m.pad[3]), m.wheel[0][3]);
        let mesh = self.meshes.get(m.meshes[0] as usize)?;
        let (mut z, mut x) = (vec![], vec![]);
        let (rise, reach) = EDGE_LEAN_DEG.to_radians().sin_cos();
        let mut edge = (f32::NEG_INFINITY, belt);
        for (first, count) in [(mesh.first_index, mesh.index_count), (mesh.glass_first, mesh.glass_count)] {
            for &i in self.indices.get(first as usize..(first + count) as usize)? {
                let v = self.vertices.get((mesh.base_vertex + i as i32) as usize)?;
                let part = (v.tag >> 16) & 0xff;
                let near = (top - ROOF_M..=top + 0.02).contains(&v.pos[1]) && v.pos[0].abs() <= half_width;
                if part != 0 && part != WHEEL_NONE {
                    continue;
                }
                if near {
                    z.push(v.pos[2]);
                    x.push(v.pos[0].abs());
                }
                let height = v.pos[1] * scale;
                if v.pos[2] > nose && v.pos[0].abs() < 0.5 * half_width && (EDGE_M[0]..=EDGE_M[1]).contains(&height) {
                    let touch = v.pos[2] * reach + v.pos[1] * rise;
                    if touch > edge.0 {
                        edge = (touch, v.pos[1]);
                    }
                }
            }
        }
        if z.len() < 3 {
            return None;
        }
        let roof = [quantile(&mut z, 0.01), quantile(&mut z, 0.99), quantile(&mut x, 0.98)];
        Some(Cabin { foot_y: belt * scale, roof_y: top * scale, foot: [tail, nose, half_width].map(|v| v * scale), roof: roof.map(|v| v * scale), nose_y: edge.1.min(belt) * scale })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::{CookOptions, PeopleSource};

    /// Every drawn body has a cabin inside its box, and the cars that have a bonnet leave it free.
    #[test]
    fn the_fleets_cabins_are_measured_on_their_bodies() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions { fleet_v4: true, car_materials: true, ..Default::default() };
        let lib = Library::load_opts(&root, None, &PeopleSource::Off, opts).unwrap();
        let mut bonnets = 0;
        for (name, &id) in &lib.meta.vehicle_models {
            let g = lib.vehicle_chassis_geometry(id, 1.0).unwrap();
            let c = lib.vehicle_cabin(id, 1.0).unwrap_or_else(|| panic!("{name} has no cabin"));
            let ahead = g.max_xyz_m[2] - c.foot[1];
            eprintln!(
                "{name:<20} foot {:.2} roof {:.2} of {:.2} m, bonnet {ahead:.2} m from {:.2} m high, tail {:.2} m, screen {:.2} m, width {:.2} to {:.2} of {:.2} m",
                c.foot_y, c.roof_y, g.max_xyz_m[1], c.nose_y, c.foot[0] - g.min_xyz_m[2], c.foot[1] - c.roof[1],
                2.0 * c.foot[2], 2.0 * c.roof[2], g.max_xyz_m[0] - g.min_xyz_m[0]
            );
            assert!(c.foot_y > g.min_xyz_m[1] + 0.2 && c.roof_y > c.foot_y + 0.2 && c.roof_y <= g.max_xyz_m[1] + 0.02, "{name}: {c:?}");
            assert!(c.foot[0] <= c.roof[0] + 0.05 && c.roof[1] <= c.foot[1] + 0.05 && c.roof[2] <= c.foot[2] + 0.01, "{name}: {c:?}");
            assert!((0.6..=c.foot_y).contains(&c.nose_y), "{name}: {c:?}");
            bonnets += usize::from(ahead > 0.6 && c.nose_y < c.foot_y);
        }
        assert!(bonnets >= 8, "{bonnets} bodies with a bonnet");
    }
}
