//! `--weld-kit-vertices` (off by default; read at cook): a building's vertices
//! that are byte for byte the same become one, and its indices point at it.
//! Triangles, their order and their corner order stay. Nothing that draws a
//! kit pack reads a vertex's number (`vs` reads it for `kind` 6, 7 and the
//! model-role weather table only), so the picture is the same bits, the tile
//! takes less of the arena and the depth passes shade fewer vertices.
//! A front door's leaf is rewritten in place while the game runs: its vertices
//! weld only among themselves and stay one run.

use std::collections::HashMap;

use crate::kit::Pack;

/// The cache tag of welded packs (`tile_cache_key`).
pub const CACHE_TAG: &str = ":weld-kit-vertices-v1";

pub const SWITCHES: [&str; 2] = ["--weld-kit-vertices", "--no-weld-kit-vertices"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn enabled() -> bool {
    let args: Vec<String> = std::env::args().collect();
    crate::facade::last_switch(&args, SWITCHES[0], SWITCHES[1])
}

pub fn weld(pack: &mut Pack) {
    let mut vertices = Vec::with_capacity(pack.vertices.len());
    for b in &mut pack.buildings {
        let old = &pack.vertices[b.vertex_start as usize..][..b.vertex_count as usize];
        let door = b.door_first..b.door_first + b.door_count;
        let start = vertices.len() as u32;
        let mut seen: HashMap<(bool, &[u8]), u32> = HashMap::with_capacity(old.len());
        let (mut door_first, mut door_count) = (0, 0);
        let new: Vec<u32> = old
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let in_door = door.contains(&(i as u32));
                *seen.entry((in_door, bytemuck::bytes_of(v))).or_insert_with(|| {
                    let at = vertices.len() as u32 - start;
                    vertices.push(*v);
                    if in_door {
                        if door_count == 0 {
                            door_first = at;
                        }
                        door_count += 1;
                    }
                    at
                })
            })
            .collect();
        for i in &mut pack.indices[b.index_start as usize..][..b.index_count as usize] {
            *i = new[*i as usize];
        }
        b.vertex_start = start;
        b.vertex_count = vertices.len() as u32 - start;
        (b.door_first, b.door_count) = (door_first, door_count);
    }
    pack.vertices = vertices;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kit::PackBuilding;
    use crate::scene::Vertex;

    #[test]
    fn welding_keeps_every_corner_and_the_door_apart() {
        let v = |x: f32, color: u32| Vertex { pos: [x, 0., 0.], normal: 7, color };
        // two buildings; the second has a door leaf whose corners are copies of the wall's
        let mut pack = Pack {
            vertices: vec![v(0., 1), v(1., 1), v(1., 1), v(1., 2), v(0., 1), v(1., 1), v(0., 1), v(1., 1), v(1., 1), v(2., 1)],
            indices: vec![0, 1, 2, 3, 2, 0, 0, 1, 2, 3, 4, 5],
            buildings: vec![
                PackBuilding { vertex_count: 4, index_count: 6, ..Default::default() },
                PackBuilding { vertex_start: 4, vertex_count: 6, index_start: 6, index_count: 6, door_first: 2, door_count: 3, ..Default::default() },
            ],
            ..Default::default()
        };
        let corners = |p: &Pack| -> Vec<Vertex> {
            p.buildings
                .iter()
                .flat_map(|b| p.indices[b.index_start as usize..][..b.index_count as usize].iter().map(|&i| p.vertices[(b.vertex_start + i) as usize]))
                .collect()
        };
        let before = corners(&pack);
        weld(&mut pack);
        assert!(corners(&pack) == before);
        let b = &pack.buildings;
        assert_eq!((b[0].vertex_start, b[0].vertex_count), (0, 3));
        // wall: (0, 1) and (1, 1); door: its own (0, 1) and (1, 1); wall: (2, 1)
        assert_eq!((b[1].vertex_start, b[1].vertex_count, b[1].door_first, b[1].door_count), (3, 5, 2, 2));
        let once = pack.clone();
        weld(&mut pack);
        assert!(pack == once, "welding a welded pack changes nothing");
    }
}
