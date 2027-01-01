use super::*;
use eo_landmarks::grove::{self, TEA_TREE, Tree, UNDERSTORY};

fn sources() -> Vec<LowSource> {
    let site = &grove::SITES[0];
    let tea = Tree {
        at: [8., 52., -21.],
        height: 4.5,
        radius: 2.6,
        species: TEA_TREE,
        seed: 232,
    };
    let trees = [
        tea,
        Tree {
            species: grove::MONTEREY_PINE,
            ..tea
        },
        Tree {
            species: UNDERSTORY,
            at: [12., 52., -20.],
            seed: 11,
            ..tea
        },
        Tree {
            at: [18., 51., -20.],
            seed: 33,
            ..tea
        },
    ];
    let (remaining, _) = grove::split_for_models(&trees);
    let mut landmark =
        grove::landmark4_with(site, [0.; 2], &remaining, &trees, &|_, _| Some(52.)).unwrap();
    let sources = grove::low_sources(site, &trees, &landmark).unwrap();
    assert_eq!(
        sources.iter().map(|s| s.ordinal).collect::<Vec<_>>(),
        [0, 2, 3]
    );
    assert_eq!(sources[0].trunks.end, sources[1].trunks.start);
    landmark
        .draws
        .iter_mut()
        .find(|d| d.key == "crowns")
        .unwrap()
        .mesh
        .indices[0] += 1;
    assert!(grove::low_sources(site, &trees, &landmark).is_none());
    sources
}

const OFF: Demand = Demand { camera: 0, c0: 0 };
const SUN: Demand = Demand { camera: 0, c0: 1 };
const EYE: Demand = Demand { camera: 2, c0: 0 };
fn stream(epoch: u64, atlas: bool) -> Stream {
    Stream::new(sources(), Materials::register(&mut vec![], atlas), 3, epoch).unwrap()
}
fn step(s: &mut Stream, serial: u64, d: [Demand; 3]) -> Frame {
    s.advance(
        serial,
        serial - 1,
        &d,
        &mut (2 * 1024 * 1024),
        &mut 32,
        |_| true,
    )
}
#[test]
fn ovate_geometry_publishes_with_root_weights_and_one_shared_slot() {
    let mut s = stream(7, false);
    let mut cook = GroveCook::with_ovate_blades(true);
    let tree = &s.sources()[1].tree;
    let fit = cook.cook(tree).unwrap();
    assert!(fit.ovate_blades);
    let uv = fit.mesh.uvs.clone();
    let joints = fit.joints.clone();
    let packed = Packed::new(fit, s.materials).unwrap();
    assert_eq!(packed.vertices.len(), 23433 - 1098);
    assert_eq!(packed.indices.len(), 54144 + 732 * 3);
    for joint in joints {
        let root = joint.root as usize;
        let support = packed.vertices[joint.support as usize];
        let leaf = &packed.vertices[root..root + 6];
        assert_eq!(leaf[0].pos, support.pos);
        assert_eq!(leaf[0].pad, support.pad);
        let start = f32::from_bits(support.pad);
        for (k, v) in leaf.iter().enumerate() {
            let w = f32::from_bits(v.pad);
            assert!((w - (start + (1. - start) * 0.4 * uv[root + k][1])).abs() <= 1e-6);
        }
    }
    let mut bad = cook.cook(tree).unwrap();
    bad.ovate_blades = false;
    assert!(Packed::new(bad, s.materials).is_none());

    for serial in 1..=5 {
        let f = step(&mut s, serial, [OFF, Demand { camera: 2, c0: 1 }, OFF]);
        if let Some(job) = f.job {
            assert_eq!(serial, 1);
            assert!(s.accept(job.cook(&mut cook)));
        }
        assert_eq!(f.pairs[1].is_some(), serial >= 4);
    }
}

#[test]
fn resident_pair_or_original() {
    let mut s = stream(1, true);
    let mut cook = GroveCook::default();
    let mut v = vec![];
    let mut i = vec![];
    for serial in 1..=6 {
        let mut bytes = 2 * 1024 * 1024;
        let mut writes = 32;
        let f = s.advance(
            serial,
            serial - 1,
            &[OFF, SUN, OFF],
            &mut bytes,
            &mut writes,
            |write| {
                match write {
                    CopySpan::Vertices { offset, bytes } => {
                        assert_eq!(offset, v.len());
                        v.extend_from_slice(bytes);
                    }
                    CopySpan::Indices { offset, bytes } => {
                        assert_eq!(offset, i.len());
                        i.extend_from_slice(bytes);
                    }
                }
                true
            },
        );
        assert!(2 * 1024 * 1024 - bytes <= MAX_COPY);
        assert_eq!(f.pairs[1].is_some(), serial >= 4);
        if serial >= 4 {
            assert!(s.replacement(&f, 1, true, true).is_some());
            assert!(s.replacement(&f, 1, true, false).is_none());
            assert!(s.replacement(&f, 1, false, true).is_none());
        }
        if serial == 1 {
            assert!(s.accept(f.job.unwrap().cook(&mut cook)));
        } else {
            assert!(f.job.is_none());
        }
        if serial > 4 {
            assert_eq!(writes, 32);
        }
    }
    assert_eq!((v.len(), i.len()), (23433 * 32, 54144 * 4));
    let original = cook.cook(&s.sources()[1].tree).unwrap();
    for joint in original.joints {
        let data = |ix: u32| &v[ix as usize * 32..][..32];
        let (a, b) = (data(joint.root), data(joint.support));
        assert_eq!(&a[..12], &b[..12]);
        assert_eq!(&a[28..], &b[28..]);
        assert_eq!(&a[16..20], &[0, 128, 255, 255]);
        assert_eq!(a[23], 255);
        assert_ne!(&a[24..28], &b[24..28]);
    }
    assert!(step(&mut s, 7, [OFF; 3]).pairs.iter().all(Option::is_none));
    assert!(step(&mut s, 8, [OFF, EYE, SUN]).pairs[1].is_some());
    let changed = step(&mut s, 9, [EYE, SUN, OFF]);
    assert!(changed.pairs.iter().all(Option::is_none));
    let result = changed.job.unwrap().cook(&mut cook);
    assert!(result.mesh.is_some());
    assert!(s.accept(result));
    for serial in 10..=13 {
        let frame = step(&mut s, serial, [EYE, SUN, OFF]);
        assert!(frame.pairs[1].is_none());
        assert_eq!(frame.pairs[0].is_some(), serial == 13);
    }
}
#[test]
fn cancelled_fill_atlas_failure_and_late_completion() {
    let mut cook = GroveCook::default();
    let mut s = stream(2, false);
    let d = [SUN, OFF, OFF];
    let job = step(&mut s, 1, d).job.unwrap();
    let completion = job.cook(&mut cook);
    assert!(completion.mesh.is_none());
    assert!(s.accept(completion));
    assert!(step(&mut s, 2, d).job.is_none());
    let d = [OFF, EYE, OFF];
    let stale = step(&mut s, 3, d).job.unwrap().cook(&mut cook);
    let mut fresh = stream(3, true);
    let current = step(&mut fresh, 3, d).job.unwrap().cook(&mut cook);
    assert!(!fresh.accept(stale));
    assert!(fresh.accept(current));
    let mut bytes = 67;
    let mut writes = 1;
    let f = fresh.advance(4, 3, &d, &mut bytes, &mut writes, |_| true);
    assert_eq!((bytes, writes), (3, 0));
    assert!(f.pairs[1].is_none());
    let f = fresh.advance(5, 3, &d, &mut 4096, &mut 1, |_| false);
    assert!(f.pairs[1].is_none());
    let no_reuse = fresh.advance(6, 3, &d, &mut 4096, &mut 1, |_| panic!());
    assert!(no_reuse.job.is_none());
    let retry = fresh.advance(7, 4, &d, &mut 4096, &mut 1, |_| panic!());
    assert!(retry.job.is_some());
    assert!(retry.pairs.iter().all(Option::is_none));
}
#[test]
fn bounded_pressure_pins_unretired_slots() {
    let mut rows = vec![];
    let reference = sources();
    for i in 0..40 {
        let mut src = reference[if i < 12 { 0 } else { 1 }].clone();
        src.ordinal = i;
        rows.push(src);
    }
    let mut s = Stream::new(rows, Materials::register(&mut vec![], true), 36, 17).unwrap();
    let mut cook = GroveCook::default();
    let mut demand = [SUN; 40];
    demand[..5].fill(EYE);
    let mut filled = 0;
    let mut last = None;
    for k in 1..=160 {
        let f = s.advance(k, 0, &demand, &mut (2 * 1024 * 1024), &mut 32, |span| {
            let (offset, end, limit) = match span {
                CopySpan::Vertices { offset, bytes } => {
                    (offset, offset + bytes.len(), VERTEX_BYTES)
                }
                CopySpan::Indices { offset, bytes } => {
                    (offset, offset + bytes.len(), SLOT_BYTES - VERTEX_BYTES)
                }
            };
            assert!(end <= 36 * limit && offset / limit == (end - 1) / limit);
            true
        });
        let current = f.pairs.iter().flatten().count();
        assert!((filled..=34).contains(&current));
        filled = current;
        if let Some(job) = f.job {
            assert!(s.accept(job.cook(&mut cook)));
        } else {
            last = Some(f);
        }
    }
    assert_eq!(filled, 34);
    let old = last.unwrap();
    assert_eq!(
        old.pairs
            .iter()
            .flatten()
            .map(|p| p.slot)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        34
    );
    demand[..6].fill(OFF);
    demand[34..].fill(EYE);
    for k in 161..=173 {
        let frame = s.advance(k, 0, &demand, &mut (2 * 1024 * 1024), &mut 32, |_| true);
        if let Some(job) = frame.job {
            assert!(s.accept(job.cook(&mut cook)));
        }
        assert!(s.replacement(&old, 7, true, true).is_none());
        assert!(frame.pairs.iter().flatten().count() <= 30);
    }
    let mut current = 0;
    for k in 174..=200 {
        let frame = s.advance(k, k - 1, &demand, &mut (2 * 1024 * 1024), &mut 32, |_| true);
        current = frame.pairs.iter().flatten().count();
        if let Some(job) = frame.job {
            assert!(s.accept(job.cook(&mut cook)));
        }
    }
    assert_eq!(current, 34);
}

#[test]
fn worker_backpressure_does_not_block_future_admission() {
    let mut s = stream(9, true);
    let job = step(&mut s, 1, [OFF, EYE, OFF]).job.unwrap();
    assert!(step(&mut s, 2, [SUN, OFF, OFF]).job.is_none());
    assert!(!s.accept(job.decline()));
    let job = step(&mut s, 3, [SUN, OFF, OFF]).job.unwrap();
    assert!(s.accept(job.decline()));
    assert!(step(&mut s, 4, [SUN, OFF, OFF]).job.is_some());
}

#[test]
fn grove_voxels_bind_real_species_roles_and_reuse_only_identical_geometry() {
    let mut cook = GroveCook::with_ovate_blades(true);
    let mut rows = sources();
    rows[2].tree = rows[0].tree;
    rows[2].tree.at[0] += 11.;
    let mut table = vec![];
    let materials = Materials::register(&mut table, true);
    let library = assembly::Library::new(&rows, materials, 61, table.len()).unwrap();
    assert_eq!(library.next, 67);
    assert!(assembly::Library::new(&rows, materials, u32::MAX - 1, table.len()).is_none());
    let mut duplicates = rows.clone();
    duplicates[1].ordinal = duplicates[0].ordinal;
    assert!(assembly::Library::new(&duplicates, materials, 0, table.len()).is_none());

    let mut tea = Packed::new(cook.cook(&rows[0].tree).unwrap(), materials).unwrap();
    let bush = Packed::new(cook.cook(&rows[1].tree).unwrap(), materials).unwrap();
    let a = library.cook(0, &rows[0], &tea).unwrap();
    let b = library.cook(1, &rows[1], &bush).unwrap();
    let c = library.cook(2, &rows[2], &tea).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        a.assembly.geometry(),
        c.assembly.geometry()
    ));
    assert!(!std::sync::Arc::ptr_eq(
        a.assembly.geometry(),
        b.assembly.geometry()
    ));
    assert!(library.cook(0, &rows[1], &bush).is_err());
    let mut all_owners = std::collections::BTreeSet::new();
    for (i, mesh, data) in [(0, &tea, &a), (1, &bush, &b), (2, &tea, &c)] {
        let mut seen = 0;
        for run in data.assembly.bindings() {
            let producer = run.cluster.primitive;
            assert_eq!(producer.key.object, rows[i].ordinal as u64);
            all_owners.insert(producer.scene_id);
            for sample in run.samples() {
                let at = sample.source_triangle as usize * 3;
                let corners = &mesh.indices[at..at + 3];
                assert!(corners.contains(&u32::from(sample.cell.bone)));
                for &index in corners {
                    assert_eq!(
                        mesh.vertices[index as usize].material,
                        producer.resolved_material
                    );
                    assert_eq!(u32::from(index >= mesh.wood_vertices), producer.key.part);
                }
                seen += 1;
            }
        }
        assert_eq!(seen, data.samples);
    }
    assert_eq!(all_owners, (61..67).collect());
    let revision = |s: &assembly::Source| s.assembly.clusters().next().unwrap().primitive.revision;
    assert_eq!(revision(&a), revision(&c));
    let mut changed = rows.clone();
    changed[0].tree.species = UNDERSTORY;
    let other = assembly::Library::new(&changed, materials, 61, table.len()).unwrap();
    let next = other.cook(0, &changed[0], &bush).unwrap();
    assert_ne!(revision(&a), revision(&next));
    assert!(other.cook(0, &changed[0], &tea).is_err());
    tea.vertices[0].pad = 0.123f32.to_bits();
    let modified = library.cook(0, &rows[0], &tea).unwrap();
    assert_ne!(revision(&a), revision(&modified));
}

#[test]
fn grove_voxels_retire_old_species_and_preserve_ordinary_fallback() {
    let mut cook = GroveCook::default();
    let mut rows = sources();
    let mut extra = rows[1].clone();
    extra.ordinal = 14;
    extra.tree.at[2] += 20.;
    rows.push(extra);
    let mut table = vec![];
    let materials = Materials::register(&mut table, true);
    let mut s = Stream::new(rows, materials, 3, 17).unwrap();
    assert_eq!(s.prepare_assemblies(100, table.len()), Some(108));

    let mut serial = 0;
    let mut previous = std::collections::HashMap::new();
    let mut recycled = false;
    for index in 0..4 {
        let mut demand = [OFF; 4];
        demand[index] = if index % 2 == 0 { EYE } else { SUN };
        let mut ready = None;
        for _ in 0..8 {
            serial += 1;
            let mut frame = s.advance(
                serial,
                serial - 1,
                &demand,
                &mut (2 * 1024 * 1024),
                &mut 32,
                |_| true,
            );
            if let Some(job) = frame.job.take() {
                assert!(frame.pairs[index].is_none());
                assert!(s.accept(job.cook(&mut cook)));
            }
            if let Some((_, pair)) = s.replacement(&frame, index, true, true) {
                ready = Some(pair);
                break;
            }
        }
        let pair = ready.expect("complete paired upload");
        assert!(s.assembly(index, pair).is_ok());
        if let Some((old, stale)) = previous.insert(pair.slot, (index, pair)) {
            recycled = true;
            assert!(s.assembly(old, stale).is_err());
            assert!(s.assembly(index, stale).is_err());
            assert!(s.assembly(old, pair).is_err());
        }
    }
    assert!(recycled);

    // Reject only the assembly when its identities cannot be reserved.
    let mut fallback = stream(21, true);
    assert!(fallback.prepare_assemblies(u32::MAX, table.len()).is_none());
    let mut parent = None;
    for serial in 1..=6 {
        let mut f = step(&mut fallback, serial, [OFF, EYE, OFF]);
        if let Some(job) = f.job.take() {
            assert!(fallback.accept(job.cook(&mut cook)));
        }
        parent = fallback
            .replacement(&f, 1, true, true)
            .map(|(_, pair)| pair);
    }
    assert!(fallback.assembly(1, parent.unwrap()).is_err());
}

#[test]
fn grove_voxels_commit_complete_pages_and_keep_shadow_only_turns() {
    use crate::rigid_vegetation::assembly::voxel::Brick;
    let mut stream = stream(44, true);
    stream.prepare_assemblies(60, 4).unwrap();
    let mut cook = GroveCook::with_ovate_blades(true);
    let mut serial = 0;
    let mut previous = None;
    for index in [0, 1, 2] {
        let mut demand = [OFF; 3];
        demand[index] = if index == 1 { SUN } else { EYE };
        let mut ready = None;
        for _ in 0..8 {
            serial += 1;
            let mut frame = step(&mut stream, serial, demand);
            if let Some(job) = frame.job.take() {
                assert!(stream.accept(job.cook(&mut cook)));
            }
            if let Some((_, pair)) = stream.replacement(&frame, index, true, true) {
                ready = Some(pair);
                break;
            }
        }
        let pair = ready.unwrap();
        if let Some((old, old_pair)) = previous {
            assert_eq!(
                stream.upload_voxels(old, old_pair, &mut 1024, &mut 1, |_, _| panic!()),
                Err(voxels::STALE)
            );
        }
        previous = Some((index, pair));
        let prefix = stream.sources.len();
        let limit = voxels::tail_words(prefix, 3, usize::MAX).unwrap() + prefix;
        assert!(voxels::tail_words(prefix, 3, limit * 4 - 1).is_none());
        let mut buffer = vec![u32::MAX; limit];
        let mut copy = |at: usize, data: &[u8]| {
            bytemuck::cast_slice_mut::<_, u8>(&mut buffer)[at..at + data.len()]
                .copy_from_slice(data);
            true
        };
        let mut bytes = 12;
        let mut writes = 1;
        assert_eq!(
            stream.upload_voxels(index, pair, &mut bytes, &mut writes, &mut copy),
            Err("grove voxel upload pending")
        );
        assert_eq!((bytes, writes), (0, 0));
        let mut allowance = MAX_COPY;
        assert_eq!(
            stream.upload_voxels(index, pair, &mut allowance, &mut 1, |_, _| false),
            Err("grove voxel upload refused")
        );
        assert_eq!(allowance, MAX_COPY);
        let span = stream
            .upload_voxels(index, pair, &mut allowance, &mut 1, copy)
            .unwrap();
        assert!(span.pages > 0 && span.reach.is_some());
        assert!(buffer[..prefix].iter().all(|&w| w == u32::MAX));
        let first = (span.first - voxels::TAG) as usize;
        assert_eq!(first % 128, 0);
        let mut offset = first / 128 * 520;
        let source = stream.assembly(index, pair).unwrap();
        assert_eq!(span.samples as usize, source.samples);
        let end = offset + source.samples * 4 + source.samples.div_ceil(128) * 8;
        let mut n = 0usize;
        for binding in source.assembly.bindings() {
            for sample in binding.samples() {
                if n % 128 == 0 {
                    offset += 8;
                }
                let chunk = (first + n) / 128 * 520;
                assert_eq!(offset, chunk + 8 + n % 128 * 4);
                let tag = buffer[offset + 1] >> 24;
                let role = tag >> 7;
                assert_eq!(role, binding.cluster.primitive.key.part);
                let header = chunk + role as usize * 4;
                assert_eq!(buffer[header], index as u32);
                assert_eq!(
                    buffer[header + 1],
                    binding.cluster.primitive.resolved_material
                );
                let block = (tag & 127) as usize;
                assert!(block < buffer[header + 3] as usize);
                let address = header + buffer[header + 2] as usize + block * 5;
                assert!(address >= end);
                assert_eq!(
                    &buffer[address..address + 5],
                    &binding.cluster.bricks[block]
                );
                let brick =
                    Brick::unpack(buffer[address..address + 5].try_into().unwrap()).unwrap();
                let relative = (n % 128) - brick.first as usize;
                let bit = (0u32..64)
                    .filter(|&bit| brick.occupied & (1u64 << bit) != 0)
                    .nth(relative)
                    .unwrap();
                assert_ne!(brick.occupied & (1u64 << bit), 0);
                let cell = std::array::from_fn(|k| brick.origin[k] + ((bit >> (2 * k)) & 3) as i32);
                assert_eq!(cell, sample.cell.position);
                assert_eq!(brick.bone, sample.cell.bone);
                assert!(buffer[offset] >> 24 > 0);
                assert!((0.0..=1.0).contains(&f32::from_bits(buffer[offset + 3])));
                offset += 4;
                n += 1;
            }
        }
        assert_eq!(n, source.samples);
        assert_eq!(offset, end);
        serial += 1;
        demand[index] = EYE;
        let frame = step(&mut stream, serial, demand);
        assert_eq!(frame.pairs[index], Some(pair));
        assert_eq!(
            stream.upload_voxels(index, pair, &mut 0, &mut 0, |_, _| panic!()),
            Ok(span)
        );
    }
}

#[test]
fn grove_voxels_gpu_decodes_both_mask_halves_signed_origins_and_support() {
    use crate::rigid_vegetation::assembly::voxel::Brick;
    // Distinct addresses, including negative high bits in the split Y lane.
    let origin = [-512, -1665, 512];
    let mut pages = Vec::new();
    for bit in 0..64 {
        let words = Brick {
            origin,
            occupied: 1u64 << bit,
            first: 0,
            bone: 9,
        }
        .pack()
        .unwrap();
        pages.extend(words);
    }
    let mut src = format!(
        "{}\nconst PR_GROVE_VOXELS: bool = true;\nconst PR_GROVE_TAG: u32 = {}u;\nconst PR_GROVE_PITCH: f32 = {};\n{}",
        crate::rigid_vegetation::draw::shader(),
        voxels::TAG,
        assembly::PITCH_M,
        crate::wgsl!("voxels.wgsl")
    );
    src += r#"
@group(0) @binding(0) var<storage, read_write> result: array<vec4f>;
@group(0) @binding(1) var<storage, read> page: array<u32>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let bit = id.x;
    let base = bit * 5u;
    let marker = PR_GROVE_TAG + bit;
    let block = vec4u(page[base], page[base + 1u], page[base + 2u], page[base + 3u]);
    let payload = vec4u(0x7f007f00u, (bit << 24u) | 0x0000ffffu, 0xffff0000u, bitcast<u32>(0.375));
    let a = pr_grove_vertex(0u, 7u, bit, payload, block);
    let b = pr_grove_vertex(2u, 7u, bit, payload, block);
    let c = pr_grove_vertex(0u, 7u, bit ^ 1u, payload, block);
    let d = pr_grove_vertex(2u, 7u, bit ^ 1u, payload, block);
    let good = pr_grove_marker(marker, 5u, false) && !pr_grove_marker(bit, 0u, false)
        && !pr_grove_marker(marker, 0u, true) && !pr_grove_marker(marker, 6u, false)
        && pr_grove_record(marker) == 8u + bit * 4u
        && pr_grove_record(marker + 128u) == 528u + bit * 4u
        && pr_grove_header(marker + 128u, payload.y | 0x80000000u) == 524u
        && pr_grove_block(524u, 12u, payload.y | 0x80000000u) == 536u + bit * 5u
        && pr_grove_bit(PR_GROVE_TAG, block.xy, page[base + 4u]) == bit
        && pr_grove_bit(marker + 64u, vec2u(0xffffffffu), 64u | (9u << 16u)) == bit
        && all(a.uv == vec2f(0., 1.))
        && all(a.color == vec4f(1., 1., 0., 1.));
    result[bit * 2u] = vec4f((a.pos + b.pos) * 0.5, a.sway);
    result[bit * 2u + 1u] = vec4f(distance(a.pos, b.pos), distance(c.pos, d.pos),
        f32(a.material), select(0., 1., good));
}
"#;
    let Some(rows) = crate::metal_energy_tests::read_grid_with_input(
        src,
        64,
        1,
        Some((1, bytemuck::cast_slice(&pages))),
    ) else {
        return;
    };
    for (bit, row) in rows.iter().enumerate() {
        for k in 0..3 {
            let position = origin[k] + ((bit >> (2 * k)) & 3) as i32;
            assert_eq!(row[k], (position as f32 + 0.5) * assembly::PITCH_M);
        }
        assert_eq!(row[3], 0.375);
        assert!((row[4] - std::f32::consts::SQRT_2 * assembly::PITCH_M).abs() < 1e-5);
        assert_eq!(row[5..], [0., 7., 1.]);
    }
}

#[test]
fn grove_voxels_whole_wood_and_blade_packets_fit_one_grove_transfer() {
    use crate::cluster_geometry::{PAGE_INDICES, brick::pages::Layout};
    let mut cook = GroveCook::with_ovate_blades(true);
    let rows = sources();
    let mut table = Vec::new();
    let materials = Materials::register(&mut table, true);
    let library = assembly::Library::new(&rows, materials, 0, table.len()).unwrap();
    let mut sizes = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let mesh = Packed::new(cook.cook(&row.tree).unwrap(), materials).unwrap();
        let source = library.cook(i, row, &mesh).unwrap();
        let clusters = source.assembly.clusters().collect::<Vec<_>>();
        let pages = Layout::pack(&clusters).unwrap().page_count();
        let bytes = (pages * PAGE_INDICES + source.samples * 4 + source.samples.div_ceil(128) * 8)
            * size_of::<u32>();
        sizes.push((
            row.tree.species.name,
            row.tree.seed,
            source.samples,
            pages,
            bytes,
        ));
    }
    eprintln!("grove source, seed, samples, pages, bytes: {sizes:?}");
    assert!(sizes.iter().all(|t| t.4 <= MAX_COPY), "{sizes:?}");
}
