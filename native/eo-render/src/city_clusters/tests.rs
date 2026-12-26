use super::*;
use crate::cache_visibility_test::validate;
use crate::kit::{PackArrival, PackBuilding, PackSource, RUNG_NEAR, Pack};
use crate::scene::ObjectKind;

/// `triangles` of one building, their corners at places of their own.
fn building(pack: &mut Pack, triangles: u32, door: std::ops::Range<u32>, tier_a: u32) {
    let (vertex_start, index_start) = (pack.vertices.len() as u32, pack.indices.len() as u32);
    for t in 0..triangles {
        for k in 0..3 {
            let pos = [t as f32 + 0.25 * k as f32, (k == 1) as u32 as f32, pack.buildings.len() as f32 * 10.0];
            pack.vertices.push(Vertex { pos, normal: 0, color: (t % 3) << 24 });
            pack.indices.push(3 * t + k);
        }
    }
    pack.buildings.push(PackBuilding {
        vertex_start,
        vertex_count: 3 * triangles,
        index_start,
        index_count: 3 * triangles,
        tier_a_index_count: 3 * tier_a,
        door_first: door.start,
        door_count: door.end - door.start,
        ..Default::default()
    });
}

fn arrival(pack: Pack, glass: Vec<u32>) -> PackArrival {
    let mut a = PackArrival {
        pack, source: PackSource::Cooked, ms: 0., stats: Default::default(),
        vbytes: vec![], ibytes: vec![], nv: 0, ni: 0, opaque_glass_counts: vec![],
    }
    .into_upload();
    a.opaque_glass_counts = glass;
    a
}

#[test]
fn every_wall_triangle_is_in_exactly_one_cluster_in_order() {
    let mut pack = Pack { rung: RUNG_NEAR, ..Default::default() };
    building(&mut pack, 300, 0..0, 0);
    // a door's leaf at triangle 140, panes of glass and see-through panes at the end
    building(&mut pack, 270, 420..426, 5);
    building(&mut pack, 1, 0..0, 0);
    let buildings = pack.buildings.clone();
    let ranges = cook(&arrival(pack, vec![0, 3 * 7, 0]));
    assert_eq!(ranges.len(), 3);
    for (r, (b, triangles)) in ranges.iter().zip(buildings.iter().zip([300u32, 270 - 5 - 7, 1])) {
        assert_eq!((r.first, r.count), (b.index_start, 3 * triangles));
        assert_eq!(r.records.len() as u32, triangles.div_ceil(CHUNK));
        assert_eq!(r.palette[0], if triangles > 2 { 0b111 } else { 1 });
        // triangle t's corners lie at x = t .. t + 0.5, so the boxes partition the triangles in order
        for (k, record) in r.records.iter().enumerate() {
            let first = k as u32 * CHUNK;
            let last = (first + CHUNK).min(triangles) - 1;
            assert_eq!((record.span >> 7, (record.span & 127) + 1), (first, last - first + 1));
            assert_eq!(record.lo[0], first as f32);
            assert_eq!(record.hi[0], last as f32 + 0.5);
        }
    }
    // only the cluster that holds the door's vertices never culls
    assert_eq!(ranges[1].records.iter().map(|r| r.moves).collect::<Vec<_>>(), [0, 1, 0]);
    assert!(ranges[0].records.iter().chain(&ranges[2].records).all(|r| r.moves == 0));
}

#[test]
fn records_go_to_the_object_that_draws_the_whole_range() {
    let range = |first, count| Range { first, count, ..Default::default() };
    let kit = |first, count| GpuObject::new(ObjectKind::Kit, [0.; 3], [1.; 3], first, count, 0);
    let mut glass = kit(1600, 30);
    glass.far_index_count = crate::kit::GLASS_PART_MARK;
    let mut pane = kit(1630, 6);
    pane.kind |= crate::scene::BLEND_BIT;
    let objects = [kit(1000, 600), glass, pane, kit(1700, 9)];
    let ranges = vec![range(0, 600), range(600, 30), range(630, 6), range(700, 12)];
    let placed = place(ranges, &objects, 1000, 50);
    assert_eq!(placed.len(), 1);
    assert_eq!((placed[0].object, placed[0].first_index, placed[0].range.first), (50, 1000, 0));
}

#[test]
fn a_phase_numbers_its_lists_one_after_the_other() {
    let list = |base, bound| List { base, word: base + 1, bound };
    let p = phase(&[list(0, 5), list(100, 0), list(200, 70)], 2, 9, (640, 360), 1, CAP).unwrap();
    assert_eq!((p.count, p.commands, p.late_first, p.records), (3, 75, 2, 9));
    assert_eq!(&p.groups[..3], &[[0, 1, 0, 5], [100, 101, 5, 0], [200, 201, 5, 70]]);
    assert!(phase(&[list(0, CAP), list(1, 1)], 2, 9, (1, 1), 1, CAP).is_none(), "too many commands");
    assert!(phase(&[list(0, 0); GROUPS + 1], 0, 9, (1, 1), 1, CAP).is_none());
}

/// The kernels of `scan.wgsl` step by step, over the same buffer layout.
fn scan(data: &mut [u32], n: usize) {
    let cap = CAP as usize;
    let (l1, l2, total) = (cap, cap + cap / 64, cap + cap / 64 + cap / 4096);
    let blocks = n.min(cap).div_ceil(64);
    let tops = blocks.div_ceil(64);
    for b in 0..blocks {
        data[l1 + b] = data[b * 64..b * 64 + 64].iter().sum();
    }
    for b in 0..tops {
        data[l2 + b] = data[l1 + b * 64..l1 + (b * 64 + 64).min(blocks)].iter().sum();
    }
    let exclusive = |data: &mut [u32], range: std::ops::Range<usize>, mut at: u32| {
        for i in range {
            let n = data[i];
            data[i] = at;
            at += n;
        }
        at
    };
    data[total] = exclusive(data, l2..l2 + tops, 0);
    for b in 0..tops {
        let at = data[l2 + b];
        exclusive(data, l1 + b * 64..l1 + (b * 64 + 64).min(blocks), at);
    }
    for b in 0..blocks {
        let at = data[l1 + b];
        exclusive(data, b * 64..b * 64 + 64, at);
    }
}

#[test]
fn the_prefix_sum_is_the_running_total_at_every_edge() {
    for n in [1usize, 63, 64, 65, 4095, 4096, 4097, 70_000, CAP as usize] {
        let mut data = vec![0xdead_u32; SCAN_WORDS as usize];
        // (the kernels that write the data write zeros up to the end of n's block)
        data[..n.div_ceil(64) * 64].fill(0);
        let values: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761) >> 29).collect();
        data[..n].copy_from_slice(&values);
        scan(&mut data, n);
        let mut at = 0;
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(data[i], at, "n {n}, place {i}");
            at += v;
        }
        assert_eq!(data[SCAN_WORDS as usize - 1], at, "n {n}: the total");
    }
}

#[test]
fn the_cull_and_scan_shaders_validate_and_share_their_sizes() {
    validate(&cull_source());
    validate(scan_source());
    for src in [cull_source().as_str(), scan_source()] {
        assert!(src.contains(&format!("const CAP: u32 = {CAP}u;")));
    }
    assert!(cull_source().contains(&format!("const GROUPS: u32 = {GROUPS}u;")));
    // the shader's own limit is the capacity, so `cull_source` can put another in its place
    assert!(crate::wgsl!("../city_clusters.wgsl").contains(&format!("const LIMIT: u32 = {CAP}u;")));
    let module = wgpu::naga::front::wgsl::parse_str(&cull_source()).unwrap();
    let size = |name: &str| {
        let (_, t) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).unwrap();
        t.inner.size(module.to_ctx()) as usize
    };
    assert_eq!(size("Phase"), size_of::<Phase>());
    assert_eq!(size("Record"), size_of::<Record>());
    assert_eq!(size("Entry"), size_of::<Entry>());
    // the faces pass's fragment shader writes no buffer and drops nothing
    let faces = crate::wgsl!("faces.wgsl");
    let fragment = &faces[faces.find("@fragment").unwrap()..];
    assert!(!fragment.contains("atomic") && !fragment.contains("discard"));
}

#[test]
fn a_static_kind_is_clustered_from_its_own_step() {
    let step = |kind: ObjectKind, bits: u32| {
        let mut o = GpuObject::new(kind, [0.; 3], [1.; 3], 0, 3, 0);
        o.kind |= bits;
        static_step(&o)
    };
    assert_eq!(step(ObjectKind::Street, 0), Some(2));
    for kind in [ObjectKind::Landmark, ObjectKind::LandmarkNoShadow, ObjectKind::StructureDeck, ObjectKind::Structure, ObjectKind::Skirt] {
        assert_eq!(step(kind, 0), Some(3));
        assert_eq!(step(kind, crate::scene::BLEND_BIT), None, "glass stays in its own list");
    }
    // a kit wall's records come from its worker; terrain, water and paint stay in the lists
    for kind in [ObjectKind::Kit, ObjectKind::Terrain, ObjectKind::Sea, ObjectKind::Seabed, ObjectKind::StreetPaint, ObjectKind::Building] {
        assert_eq!(step(kind, 0), None);
    }
    let table = Table { alloc: RangeAlloc::new(TABLE), of: BTreeMap::new(), held: [5, 70, 900], spans: BTreeMap::new(), full: BTreeMap::new() };
    assert_eq!([0, 1, 2, 3, 4].map(|s| table.upto(s)), [0, 5, 75, 975, 975]);
    // the shader keeps a record count apart from the step above it
    assert!(TABLE < 1 << STEP_SHIFT && TABLE >= CAP && STEPS as u32 <= 1 << (32 - STEP_SHIFT));
    let of_step = format!("(e.records >> {STEP_SHIFT}u) < phase.step");
    assert!(cull_source().contains(&of_step) && cull_source().contains(&format!("e.records & 0x{:x}u", (1u32 << STEP_SHIFT) - 1)));
}

#[test]
fn a_static_draw_is_cut_in_order_and_a_moved_vertex_keeps_its_cluster() {
    let vertices: Vec<Vertex> = (0..900u32)
        .map(|k| Vertex { pos: [(k / 3) as f32, (k % 3) as f32, 0.0], normal: if k == 500 { 26 << 24 } else { 0 }, color: 0 })
        .collect();
    let indices: Vec<u32> = (0..900).collect();
    let street = cook_draw(ObjectKind::Street as u32, &vertices, &indices).unwrap();
    assert_eq!(street.records.iter().map(|r| (r.span >> 7, (r.span & 127) + 1)).collect::<Vec<_>>(), [(0, 128), (128, 128), (256, 44)]);
    assert!(street.records.iter().all(|r| r.moves == 0), "a street's vertices stand still");
    assert_eq!(street.records[1].lo, [128.0, 0.0, 0.0]);
    // (the tag that moves a Model's escalator step)
    let model = cook_draw(ObjectKind::Model as u32, &vertices, &indices).unwrap();
    assert_eq!(model.records.iter().map(|r| r.moves).collect::<Vec<_>>(), [0, 1, 0]);
    assert!(cook_draw(ObjectKind::Street as u32, &vertices, &indices[..2]).is_none());
    assert!(cook_draw(ObjectKind::Street as u32, &vertices[..10], &indices).is_none(), "a corner outside");
    // an escalator's steps, in the landmark that casts and in the one that does not
    let steps: Vec<Vertex> = vertices.iter().map(|v| Vertex { normal: if v.normal != 0 { (crate::escalators::ESC_TAG_BYTE as u8 as u32) << 24 } else { 0 }, ..*v }).collect();
    for kind in [ObjectKind::Landmark, ObjectKind::LandmarkNoShadow] {
        let landmark = cook_draw(kind as u32, &steps, &indices).unwrap();
        assert_eq!(landmark.records.iter().map(|r| r.moves).collect::<Vec<_>>(), [0, 1, 0]);
    }
}
