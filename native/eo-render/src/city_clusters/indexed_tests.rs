//! The blocks and records of the clusters with vertex lists (`indexed.rs`), and
//! their kernels' text, on the processor.
use super::indexed::{Blocks, Record, VERTICES, grown_to, index_bytes, models};
use super::*;
use crate::scene::ObjectKind;

fn vertex(x: f32, y: f32, z: f32) -> Vertex {
    Vertex { pos: [x, y, z], normal: 0, color: 0 }
}

/// A flat grid of `n` x `n` squares (shared vertices), then `soup` triangles
/// that share none, then one that names a vertex twice.
fn mesh(n: u32, soup: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices: Vec<Vertex> = (0..(n + 1) * (n + 1)).map(|k| vertex((k % (n + 1)) as f32, (k / (n + 1)) as f32, 0.0)).collect();
    let mut indices = vec![];
    for y in 0..n {
        for x in 0..n {
            let a = y * (n + 1) + x;
            indices.extend([a, a + 1, a + n + 2, a, a + n + 2, a + n + 1]);
        }
    }
    for k in 0..soup {
        let at = vertices.len() as u32;
        vertices.extend([vertex(k as f32, 0.0, 1.0), vertex(k as f32 + 1.0, 0.0, 2.0), vertex(k as f32, 1.0, 3.0)]);
        indices.extend([at, at + 1, at + 2]);
    }
    indices.extend([0, 0, 1]);
    (vertices, indices)
}

/// The mesh's indices read back from clusters `block`: every triangle, in order.
fn back(blocks: &Blocks, block: std::ops::Range<usize>) -> Vec<u32> {
    let mut out = vec![];
    for c in &blocks.clusters[block] {
        assert_eq!(c.first_triangle as usize * 3, out.len(), "clusters follow the draw's order without a gap");
        assert!(c.triangles >= 1 && c.triangles <= CHUNK);
        assert!(c.vertices >= 1 && c.vertices as usize <= VERTICES);
        let list = &blocks.refs[c.vertex_at as usize..(c.vertex_at + c.vertices) as usize];
        let mut seen = list.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), list.len(), "a vertex once in its cluster's list");
        for &corner in &blocks.corners[c.triangle_at as usize * 3..(c.triangle_at + c.triangles) as usize * 3] {
            assert!(u32::from(corner) < c.vertices);
            out.push(list[corner as usize]);
        }
    }
    out
}

#[test]
fn every_triangle_is_in_one_cluster_once_and_in_the_draws_order() {
    let mut blocks = Blocks::default();
    // the grid fills clusters by triangles, the soup by vertices (85 triangles)
    for (n, soup) in [(20, 0), (0, 300), (9, 200), (1, 0)] {
        let (_, indices) = mesh(n, soup);
        let block = blocks.of(&indices);
        assert_eq!(back(&blocks, block.clone()), indices, "grid {n}, soup {soup}");
        if soup == 300 {
            assert!(blocks.clusters[block].iter().rev().skip(1).all(|c| c.triangles == 85), "255 vertices end a cluster of loose triangles");
        }
    }
    assert_eq!(blocks.corners.len() % 3, 0);
}

#[test]
fn draws_with_one_index_list_share_a_block_and_each_has_its_own_boxes() {
    let (mut vertices, indices) = mesh(12, 40);
    let base = vertices.len() as u32;
    // the same mesh again, moved
    let moved: Vec<Vertex> = vertices.iter().map(|v| vertex(v.pos[0] + 100.0, v.pos[1], v.pos[2] - 7.0)).collect();
    vertices.extend(moved);
    let mut blocks = Blocks::default();
    let (first, second) = (blocks.of(&indices), blocks.of(&indices));
    assert_eq!(first, second);
    let stored = blocks.refs.len();
    for base in [0, base] {
        let (records, span) = blocks.records(first.clone(), ObjectKind::Model as u32, base, &vertices).unwrap();
        assert_eq!(span, base..base + (vertices.len() / 2) as u32);
        for (r, c) in records.iter().zip(&blocks.clusters[first.clone()]) {
            assert_eq!((r.span >> 7, (r.span & 127) + 1, r.vertex_at, r.triangle_at, r.vertex_base), (c.first_triangle, c.triangles, c.vertex_at, c.triangle_at, base));
            for t in c.first_triangle..c.first_triangle + c.triangles {
                for k in 0..3 {
                    let p = vertices[(base + indices[(t * 3 + k) as usize]) as usize].pos;
                    assert!((0..3).all(|a| r.lo[a] <= p[a] && p[a] <= r.hi[a]), "triangle {t} outside its cluster's box");
                }
            }
        }
    }
    assert_eq!(blocks.refs.len(), stored);
    assert!(blocks.records(first, ObjectKind::Model as u32, base + 1, &vertices).is_none(), "a vertex outside");
}

#[test]
fn a_clusters_cone_holds_its_normals() {
    // a quarter of a cylinder
    let vertices: Vec<Vertex> = (0..34).map(|k| {
        let a = (k / 2) as f32 * 0.1;
        vertex(a.cos(), (k % 2) as f32, a.sin())
    }).collect();
    let indices: Vec<u32> = (0..16u32).flat_map(|q| [2 * q, 2 * q + 1, 2 * q + 2, 2 * q + 2, 2 * q + 1, 2 * q + 3]).collect();
    let mut blocks = Blocks::default();
    let block = blocks.of(&indices);
    let cone = blocks.records(block, ObjectKind::Model as u32, 0, &vertices).unwrap().0[0].cone;
    let part = |k: u32| f32::from((cone >> (8 * k)) as u8 as i8) / 127.0;
    let axis = glam::Vec3::new(part(0), part(1), part(2)).normalize();
    for t in indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| glam::Vec3::from(vertices[t[k] as usize].pos));
        let n = (b - a).cross(c - a).normalize();
        assert!(n.dot(axis) >= part(3) - 0.02, "{} against {}", n.dot(axis), part(3));
    }
    assert!(part(3) > 0.6, "a quarter turn");
}

#[test]
fn only_still_solid_models_without_holes_get_records() {
    let (vertices, indices) = mesh(4, 0);
    let object = |kind: ObjectKind, bits: u32, material: u32, count: u32| {
        let mut o = GpuObject::new(kind, [0.; 3], [1.; 3], 0, count, 0);
        o.kind |= bits;
        o.material = material;
        o
    };
    let all = indices.len() as u32;
    let objects = [
        object(ObjectKind::Model, 0, 0, all),
        object(ObjectKind::Model, crate::scene::BLEND_BIT, 0, all),
        object(ObjectKind::Model, 0, 1, all),
        object(ObjectKind::Model, 0, 9, all),
        object(ObjectKind::Landmark, 0, 0, all),
        object(ObjectKind::Model, 0, 0, 0),
        object(ObjectKind::Model, 0, 0, all + 3),
        object(ObjectKind::Model, 0, 0, all),
    ];
    // (material 1 has holes; 9 is not in the table)
    let got = models(&objects, &vertices, &indices, &[false, true]);
    assert_eq!(got.objects.iter().map(|o| o.0).collect::<Vec<_>>(), [0, 7]);
    assert_eq!(got.records as usize, got.objects.iter().map(|o| o.3.len()).sum::<usize>());
    assert!(got.full.is_empty());
}

#[test]
fn the_index_buffer_grows_with_what_was_wanted_and_no_further_than_the_records() {
    assert_eq!(grown_to(4096, 100, 50_000), 4096);
    assert_eq!(grown_to(4096, 4096, 50_000), 4096);
    assert_eq!(grown_to(4096, 4097, 50_000), 8192);
    assert_eq!(grown_to(8192, 100, 50_000), 8192, "it does not shrink");
    assert_eq!(grown_to(8192, 40_000, 50_000), 50_000);
    assert_eq!(grown_to(2, u32::MAX, 50_000), 50_000);
    assert_eq!(index_bytes(4096), 4096 * 1536);
}

#[test]
fn the_kernels_take_the_longer_records() {
    let parse = |src: &str| {
        let module = wgpu::naga::front::wgsl::parse_str(src).unwrap();
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap();
        module
    };
    for module in [parse(&cull_source_for(true)), parse(indexed::kernels_source())] {
        let (_, t) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Record")).unwrap();
        assert_eq!(t.inner.size(module.to_ctx()) as usize, size_of::<Record>());
    }
    parse(&cull_source_for(false));
    // the cull's prefix sums and these share their sizes
    assert!(indexed::kernels_source().contains(&format!("const GROUPS: u32 = {GROUPS}u;")));
}
