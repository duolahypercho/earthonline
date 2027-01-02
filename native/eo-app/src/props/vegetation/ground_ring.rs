//! Give authored, short-range ground cover one draw owner in the existing fine
//! ring. Keep the street tile's original source rows for collision publication.
use super::{FINE_CELL_M, FINE_LOAD_M, Kind, Plant, model_of};
use eo_render::props_lib::{GpuPropModel, NONE, is_rt_prop_model};
use std::collections::HashMap;

type Key = (i32, i32);
const _: () = assert!(eo_street::STREET_TILE_M % FINE_CELL_M == 0.0);

/// Only these static plants have unit reach and scale in props_types.wgsl.
/// classify rejects the same sphere for camera and sun before picking
/// levels. Lamp maps cull independently, so all their casters stay coarse.
fn fits(p: &Plant, models: &[GpuPropModel], center_y: Option<f32>) -> bool {
    if !matches!(p.kind, Kind::WornTurf(_) | Kind::CutTurf)
        && !matches!(p.kind, Kind::Verge(form) if form.is_plant())
    {
        return false;
    }
    let id = model_of(p.kind);
    let Some(m) = models.get(id as usize) else {
        return false;
    };
    if m.meshes[0] == NONE || m.cast[0] != 0 || m.cast[2] != 0 || is_rt_prop_model(id) {
        return false;
    }
    // pr_sphere shears the radius by length(unpack2x16snorm(pad) * 4).
    // Bound both axes including quantisation, at the instance's actual scale.
    let scale = p.scale[0].max(p.scale[1]).max(p.scale[2]);
    let r = m.radius * (1.0 + 4.0 * std::f32::consts::SQRT_2);
    let reach = m.lod[3] + scale * (glam::Vec3::from_array(m.center).length() + r);
    // The horizontal distance to the cell is no greater than the distance
    // to the plant. Allow for the entire height offset from the terrain
    // sample the fine pump uses, including when viewed across a tile seam.
    m.lod[3] > 0.0 && center_y.is_some_and(|h| reach + (p.pos[1] as f32 - h).abs() < FINE_LOAD_M)
}

struct Cell {
    tile: Key,
    rows: Vec<u32>,
    center_y: Option<f32>,
}

#[derive(Default)]
pub(in crate::props) struct GroundRing {
    cells: HashMap<Key, Cell>,
    // One flag per authored placement. Rows refer to the immutable source tile.
    owned: HashMap<Key, Vec<bool>>,
}

impl GroundRing {
    pub(in crate::props) fn index(
        &mut self,
        tile: Key,
        plants: &[Plant],
        models: &[GpuPropModel],
        terrain: impl Fn(Key) -> Option<f32>,
        rooted: impl Fn(&Plant) -> bool,
    ) {
        let mut owned = vec![false; plants.len()];
        for (i, p) in plants.iter().enumerate() {
            let [x, _, z] = p.pos;
            if eo_street::tile_key(x, z) != tile {
                continue;
            }
            let key = (
                (x / FINE_CELL_M).floor() as i32,
                (z / FINE_CELL_M).floor() as i32,
            );
            let cell = self.cells.entry(key).or_insert_with(|| Cell {
                tile,
                rows: Vec::new(),
                center_y: terrain(key),
            });
            debug_assert_eq!(tile, cell.tile);
            if !fits(p, models, cell.center_y) || !rooted(p) {
                continue;
            }
            cell.rows.push(i as u32);
            owned[i] = true;
        }
        if owned.contains(&true) {
            self.owned.insert(tile, owned);
        }
    }

    pub(in crate::props) fn owned(&self, tile: Key) -> &[bool] {
        self.owned.get(&tile).map_or(&[], Vec::as_slice)
    }

    pub(in crate::props) fn rows(&self, key: Key) -> Option<(Key, &[u32])> {
        self.cells
            .get(&key)
            .filter(|c| !c.rows.is_empty())
            .map(|c| (c.tile, c.rows.as_slice()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_landmarks::park_verge_life::Form;
    use eo_landmarks::vegetation::TIP_NONE;

    fn placement(kind: Kind, x: f64) -> Plant {
        Plant {
            kind,
            pos: [x, 12., 31.99],
            yaw: 0.85,
            scale: [1., 1.2, 0.8],
            rank: 0.2,
            tint: [0.5, 0.85, 0.4],
            grad: [-4., 4.],
            tip: TIP_NONE,
        }
    }

    fn library() -> Vec<GpuPropModel> {
        let n = model_of(Kind::Verge(Form::ParkLamp)) as usize + 1;
        let mut models = vec![GpuPropModel::default(); n];
        for (kind, limit) in [
            (Kind::CutTurf, 12.),
            (Kind::WornTurf(2), 12.),
            (Kind::Verge(Form::WoodlandIvy), 36.),
            (Kind::Verge(Form::ParkLamp), 180.),
        ] {
            models[model_of(kind) as usize] = GpuPropModel {
                lod: [3., 8., 0., limit],
                radius: 0.42,
                center: [0., 0.17, 0.],
                ..Default::default()
            };
        }
        models
    }

    #[test]
    fn one_draw_owner_across_cell_and_street_seams() {
        let mut ring = GroundRing::default();
        let models = library();
        let tile = (-1, 0);
        let ivy = Kind::Verge(Form::WoodlandIvy);
        let rows = [
            placement(ivy, -128.),
            placement(Kind::CutTurf, -32.001),
            placement(Kind::WornTurf(2), -32.),
            placement(ivy, -0.001),
            placement(Kind::Verge(Form::ParkLamp), -31.),
            placement(ivy, -1.),
        ];
        // An excavation cut the last root. The street cook still applies
        // its own clearance to rows outside the fine stream.
        ring.index(tile, &rows, &models, |_| Some(9.), |p| p.pos[0] != -1.);
        assert_eq!(ring.owned(tile), &[true, true, true, true, false, false]);
        let mut draws = Vec::new();
        for cell in -4..0 {
            if let Some((owner, indices)) = ring.rows((cell, 0)) {
                assert_eq!(owner, tile);
                for &i in indices {
                    let p = &rows[i as usize];
                    assert_eq!((p.pos[0] / FINE_CELL_M).floor() as i32, cell);
                    draws.push(super::super::instance(p));
                }
            }
        }
        let mut expected = vec![];
        super::super::instances(&rows[..4], &mut expected, &mut HashMap::new());
        assert_eq!(draws, expected);
        assert!(ring.rows((0, 0)).is_none());
        assert!(ring.owned((0, 0)).is_empty());
    }

    #[test]
    fn uncovered_casters_steep_banks_and_unknown_cells_stay_coarse() {
        let mut models = library();
        let mut p = placement(Kind::Verge(Form::WoodlandIvy), 31.99);
        let id = model_of(p.kind) as usize;
        // Allow the worst packed gradient and full height error, including
        // a camera on the far side of the neighbouring cell.
        assert!(fits(&p, &models, Some(72.)));
        assert!(!fits(&p, &models, Some(79.)));
        assert!(!fits(&p, &models, None));
        assert!(!fits(&p, &[], Some(12.)));
        models[id].cast[0] = 1;
        assert!(!fits(&p, &models, Some(12.)));
        models[id].cast[0] = 0;
        p.scale[2] = 40.;
        assert!(!fits(&p, &models, Some(12.)));
        p.scale[2] = 1.;
        models[id].lod[3] = FINE_LOAD_M;
        assert!(!fits(&p, &models, Some(12.)));
    }

    #[test]
    fn dense_outer_ground_does_not_block_a_street_tile() {
        let far = placement(Kind::WornTurf(2), -127.);
        let close = placement(Kind::WornTurf(2), 1.);
        let mut ring = GroundRing::default();
        let models = library();
        let tile = (-1, 0);
        let rows = vec![far; 120];
        ring.index(tile, &rows, &models, |_| Some(12.), |_| true);
        ring.index((0, 0), &[close], &models, |_| Some(12.), |_| true);
        let mut arena = eo_render::kit::RangeAlloc::new(100);
        assert_eq!(arena.alloc(rows.len() as u32), None);
        assert_eq!(ring.rows((-4, 0)).unwrap().1.len(), rows.len());
        // The camera at +31 m needs this street tile but not the fine cell
        // ending at -96 m. Keep its lamp and the near plant in the same arena.
        assert!(31. + 96. > FINE_LOAD_M);
        let street = 1 + ring.owned(tile).iter().filter(|&&moved| !moved).count();
        assert_eq!(arena.alloc(street as u32), Some(0));
        assert_eq!(
            arena.alloc(ring.rows((0, 0)).unwrap().1.len() as u32),
            Some(1)
        );
        assert_eq!(arena.used, 2);
    }
}
