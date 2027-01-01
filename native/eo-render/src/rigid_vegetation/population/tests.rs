use super::*;
use crate::cluster_draw::brick::trace_source::tests::library;
use crate::props_lib2::SURVEY_BASE;

// Exercise the exact address writes made by Population::update without a device.
// Spatial page ordering may reorder faces, never the corners of a face.
fn verify_sections(lib: &PropLibrary, source: usize, mesh: Mesh, indices: &[u32]) {
    let original = lib.meshes[source];
    let mut placed = original;
    placed.first = mesh.first;
    placed.cut_first = mesh.cut_first;
    assert_eq!(bytemuck::bytes_of(&placed), bytemuck::bytes_of(&mesh));
    for (old, new, count) in [
        (original.first, mesh.first, mesh.count),
        (
            original.cut_first,
            mesh.cut_first,
            mesh.cut_count.max(mesh.glass_count),
        ),
    ] {
        if count == 0 {
            continue;
        }
        let a = &lib.indices[old as usize..][..count as usize];
        let b = &indices[new as usize..][..count as usize];
        if a != b {
            let sorted = |s: &[u32]| {
                let (triangles, rest) = s.as_chunks::<3>();
                assert!(rest.is_empty());
                let mut faces = triangles.to_vec();
                faces.sort_unstable();
                faces
            };
            assert!(sorted(a) == sorted(b), "changed faces for source {source}");
        }
    }
}

impl Prepared {
    pub(crate) fn replay_entire_library(mut self, lib: &PropLibrary) {
        let n = self.meshes.len();
        let mut fallback = vec![None; n];
        let mut ids = Vec::new();
        for pool in &self.stream.pools {
            for g in &pool.groups {
                ids.push(g.id);
                // Independently derive the expected cold descriptor from every
                // owner. Any disagreement should have kept this detail pinned.
                for model in &lib.models {
                    if model.meshes.contains(&(g.id as u32)) {
                        let mid = model.meshes[1] as usize;
                        assert_ne!(g.id, mid);
                        let wanted = &self.meshes[mid];
                        assert_eq!(bytemuck::bytes_of(&g.parent), bytemuck::bytes_of(wanted));
                        fallback[g.id] = Some(mid);
                    }
                }
                assert!(fallback[g.id].is_some());
            }
        }
        assert!(!ids.is_empty());
        for (i, &m) in self.meshes.iter().enumerate() {
            verify_sections(lib, fallback[i].unwrap_or(i), m, &self.indices);
        }
        let cold = self.meshes.clone();
        let mut counts = vec![0; n * 6];
        for view in [0, 1] {
            for &id in &ids {
                counts[view * n + id] = 1;
                let mut published = false;
                self.stream.advance(&counts, |i, m, upload| {
                    if let Some(words) = upload {
                        assert_eq!(i, id);
                        assert!(words.len() <= MAX_WORDS);
                        self.indices[m.first as usize..][..words.len()].copy_from_slice(words);
                        published = true;
                    } else {
                        assert_eq!(bytemuck::bytes_of(&m), bytemuck::bytes_of(&cold[i]));
                    }
                    self.meshes[i] = m;
                });
                assert!(published, "missing upload for view {view}, mesh {id}");
                verify_sections(lib, id, self.meshes[id], &self.indices);
                counts[view * n + id] = 0;
            }
        }
        let slots = self
            .stream
            .pools
            .iter()
            .map(|p| p.owners.len())
            .sum::<usize>();
        assert_eq!(self.stream.evictions as usize, 2 * ids.len() - slots);
        for pool in &self.stream.pools {
            for (g, &slot) in pool.groups.iter().zip(pool.table.slots()) {
                let expected = if slot == MISSING {
                    fallback[g.id].unwrap()
                } else {
                    g.id
                };
                verify_sections(lib, expected, self.meshes[g.id], &self.indices);
            }
        }
        println!(
            "CPU camera and C0 replay {} groups each, {} evictions, {} bytes",
            ids.len(),
            self.stream.evictions,
            self.stream.uploads
        );
    }
}

fn fixture() -> PropLibrary {
    let mut lib = library(SURVEY_BASE as usize + 3);
    for m in &mut lib.models {
        m.meshes = [MISSING; 4];
    }
    for i in 0..4 {
        let start = lib.indices.len() as u32;
        let pattern = if i % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
        lib.indices.extend(pattern.repeat(2100));
        lib.meshes.push(Mesh {
            first: start,
            count: 300,
            cut_first: start + 300,
            cut_count: 6000,
            ..Default::default()
        });
        lib.models[SURVEY_BASE as usize + i].meshes = [i as u32 + 1, 0, 0, MISSING];
    }
    lib
}

#[test]
fn nanite_foliage_shadow_only_feedback_is_retired_on_regional_entry_gpu() -> Result<()> {
    use wgpu::util::DeviceExt;
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP foliage page feedback: {e}");
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    let (d, q) = (&ctx.device, &ctx.queue);
    let prep = Prepared::cook(&fixture(), &d.limits())?;
    let n = prep.meshes.len();
    let storage = |contents: &[u8]| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("population page fixture"),
            contents,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        })
    };
    let ibuf = storage(bytemuck::cast_slice(&prep.indices));
    let meshes = storage(bytemuck::cast_slice(&prep.meshes));
    let pop = Population::new(d, prep.stream);
    let mut views = vec![0u32; n * crate::props::VIEWS as usize];
    views[n + 1] = 1; // Only the nearest shadow cascade saw tree 1.
    let counts = storage(bytemuck::cast_slice(&views));
    let update = || pop.update(q, &ibuf, &meshes, [7., 0., 1.], 1);
    let submit = |park: bool| {
        let mut enc = d.create_command_encoder(&Default::default());
        pop.feedback(&mut enc, &counts, None);
        if park {
            pop.park();
        }
        q.submit([enc.finish()]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };

    update();
    pop.culled(false, 1);
    submit(true); // Callback arrives after the city was parked.
    update();
    let parked = pop.diagnostics();
    assert!(parked["feedback"].is_null());
    assert_eq!(parked["uploads"]["population_index_writes"], 0);

    pop.culled(false, 1);
    submit(false);
    update();
    let shadow = pop.diagnostics();
    assert_eq!(shadow["feedback"]["submitted_serial"], 2);
    assert_eq!(shadow["feedback"]["eye"], json!([7., 0., 1.]));
    assert!(shadow["feedback"]["camera_instances"].is_null());
    assert_eq!(shadow["feedback"]["c0_casters"][0], 1);
    assert_eq!(shadow["uploads"]["population_index_writes"], 1);

    views[n + 1] = 0;
    views[2] = 1;
    q.write_buffer(&counts, 0, bytemuck::cast_slice(&views));
    submit(false); // No prepass in this frame. Never reissue the previous view.
    update();
    assert_eq!(pop.diagnostics()["feedback"]["submitted_serial"], 2);
    assert_eq!(pop.diagnostics()["uploads"]["population_index_writes"], 0);
    pop.culled(true, 0);
    submit(false);
    update();
    let camera = pop.diagnostics();
    assert_eq!(camera["feedback"]["submitted_serial"], 4);
    assert_eq!(camera["feedback"]["camera_instances"][0], 1);
    assert!(camera["feedback"]["c0_casters"].is_null());
    assert_eq!(camera["uploads"]["population_index_writes"], 1);
    Ok(())
}

#[test]
fn nanite_foliage_eviction_never_leaves_a_stale_caster() -> Result<()> {
    let lib = fixture();
    let Prepared {
        mut stream,
        mut indices,
        mut meshes,
        ..
    } = Prepared::cook(&lib, &wgpu::Limits::default())?;
    let n = meshes.len();
    assert_eq!(stream.pools.len(), 1);
    assert_eq!(stream.pools[0].owners.len(), 2);
    for (frame, ids) in [[1, 2], [2, 3], [4, 3], [1, 2]].into_iter().enumerate() {
        let mut views = vec![0; n * 6];
        views[ids[0]] = 1;
        views[n + ids[1]] = 1; // only the sun sees this tree
        views[5 * n + ids[0]] = 1;
        stream.advance(&views, |id, m, words| {
            if let Some(words) = words {
                indices[m.first as usize..][..words.len()].copy_from_slice(words);
            }
            meshes[id] = m;
        });
        assert_eq!(stream.stats["feedback"]["camera_instances"][0], 1);
        assert_eq!(stream.stats["feedback"]["c0_casters"][0], 1);
        for (id, m) in meshes.iter().enumerate() {
            let expected = lib.meshes[if ids.contains(&id) { id } else { 0 }];
            assert_eq!(
                (m.count, m.cut_count),
                (expected.count, expected.cut_count),
                "frame {frame}, mesh {id}"
            );
            let words = (m.count + m.cut_count) as usize;
            assert_eq!(
                &indices[m.first as usize..][..words],
                &lib.indices[expected.first as usize..][..words]
            );
        }
    }
    assert_eq!(stream.evictions, 4);
    assert_eq!(stream.uploads, 6 * 6300 * 4);
    Ok(())
}

#[test]
fn nanite_foliage_camera_can_displace_requested_shadow_groups() -> Result<()> {
    let lib = fixture();
    let mut state = Prepared::cook(&lib, &wgpu::Limits::default())?.stream;
    let n = lib.meshes.len();
    let mut views = vec![0; 6 * n];
    views[n + 1] = 500;
    views[n + 2] = 400;
    state.advance(&views, |_, _, _| {});
    views[3] = 1;
    let mut published = Vec::new();
    state.advance(&views, |id, _, words| published.push((id, words.is_some())));
    assert_eq!(published, [(2, false), (3, true)]);
    state.advance(&views, |_, _, _| panic!("stable camera should not thrash"));
    assert_eq!(state.stats["feedback"]["camera_parent_fallback"][0], 0);
    Ok(())
}

#[test]
fn nanite_foliage_shared_mesh_requires_an_unambiguous_parent() -> Result<()> {
    let mut lib = fixture();
    lib.models[0].meshes[0] = 1; // a non-plant must never be remapped to a tree
    let prep = Prepared::cook(&lib, &wgpu::Limits::default())?;
    assert_eq!(prep.meshes[1].cut_count, 6000);
    assert!(
        prep.stream
            .pools
            .iter()
            .all(|p| p.groups.iter().all(|g| g.id != 1))
    );
    assert!(
        Prepared::cook(
            &lib,
            &wgpu::Limits {
                max_buffer_size: 16,
                ..Default::default()
            }
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn grove_payload_and_population_evictions_obey_independent_caps() {
    let slots = MAX_TRANSFERS;
    let n = 2 * slots;
    let stride = MAX_WORDS / slots;
    let words = stride / 3 * 3;
    let groups = (0..n)
        .map(|id| Detail {
            id,
            source: Mesh {
                count: words as u32,
                ..Mesh::default()
            },
            parent: Mesh::default(),
            indices: vec![id as u32; words],
            pages: 1,
        })
        .collect();
    let mut state = State {
        pools: vec![Pool {
            first: 0,
            stride,
            groups,
            plan: Streaming::new(n, []).unwrap(),
            table: Residency::new(n, slots),
            owners: vec![None; slots],
        }],
        class: vec![Some(Class::Shrub); n],
        stats: json!({}),
        uploads: 0,
        evictions: 0,
        misses: 0,
        frames: 0,
    };
    // First fill every slot, then force one eviction per incoming group.
    for pass in 0..2 {
        let mut counts = vec![0; n * 6];
        counts[pass * slots..(pass + 1) * slots].fill(1);
        let mut actual = (0, 0, 0);
        let traffic = state.advance(&counts, |_, _, indices| {
            if let Some(indices) = indices {
                actual.0 += std::mem::size_of_val(indices);
                actual.1 += 1;
            }
            actual.2 += 1;
        });
        assert_eq!(actual, (traffic.bytes, traffic.writes, traffic.descriptors));
        assert_eq!(traffic.descriptors, (pass + 1) * slots);
        assert_eq!(traffic.remaining(), (4 * (MAX_WORDS - slots * words), 0));
    }
    let quiet = state.advance(&vec![0; n * 6], |_, _, _| panic!("unrequested upload"));
    assert_eq!(quiet.remaining(), (4 * MAX_WORDS, MAX_TRANSFERS));
}
