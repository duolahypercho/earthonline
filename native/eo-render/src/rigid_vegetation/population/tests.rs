use super::*;
use crate::cluster_draw::brick::trace_source::tests::library;
use crate::props_lib2::SURVEY_BASE;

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
