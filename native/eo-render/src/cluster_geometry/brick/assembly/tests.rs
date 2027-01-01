use super::*;
use crate::cluster_geometry::{
    brick::pages::{Layout, Resident},
    submission::Key,
};
const CFG: Sampling = Sampling {
    pitch_m: 0.0625,
    rays: 64,
    backup_cells: 0.,
    entry_budget: 16384,
};

// Two synthetic leaf shapes, one broad and one tapered. Separate the
// attachment points so that every accepted sample needs its own brick.
fn foliage(n: u32, width: f32) -> Vec<Triangle> {
    (0..n)
        .map(|i| {
            let x = (i % 32) as f32 * 5.;
            let y = (i / 32) as f32 * 5.;
            let p = |u: f32, v: f32| {
                [
                    (x + u) * CFG.pitch_m,
                    (y + v) * CFG.pitch_m,
                    0.5 * CFG.pitch_m,
                ]
            };
            Triangle {
                positions: [p(0.5 - width, 0.01), p(0.5 + width, 0.01), p(0.5, 0.99)],
                normals: [[0., 0., 1.]; 3],
                joints: [(i % 2) as u16; 3],
                material: 3,
                vertices: [i * 3, i * 3 + 1, i * 3 + 2],
                source_triangle: i,
                prototype: None,
                source_blade: None,
            }
        })
        .collect()
}

fn producer(name: &str, id: u32) -> Primitive {
    Primitive {
        key: Key {
            source: name.into(),
            object: id.into(),
            part: 3,
        },
        revision: [id as u8; 32],
        scene_id: id,
        original_material: 13,
        resolved_material: 100 + id,
        rigid: false,
    }
}

fn wind(x: f32) -> [[f32; 4]; 3] {
    [[1., 0., 0., x], [0., 1., 0., 0.], [0., 0., 1., 0.]]
}

fn check(
    asset: &Assembly,
    reference: &[SurfaceVoxel],
    visible: &[Entry],
    resident: &[Page<'_>],
    frame: u64,
) -> Result<()> {
    let current = [wind(0.25), wind(-0.125)];
    let previous = [wind(-0.0625), wind(0.25)];
    let pose = Pose::Bones {
        current: &current,
        previous: &previous,
    };
    let reference: HashMap<_, _> = reference.iter().map(|s| (s.cell.position, s)).collect();
    let mut seen = BTreeSet::new();
    for (slot, cluster) in asset.clusters().enumerate() {
        let entry = visible[slot];
        assert_eq!(
            (entry.slot, entry.cluster_id, entry.material_id),
            (0, cluster.cluster_id, cluster.primitive.resolved_material)
        );
        for (local, words) in cluster.bricks.iter().enumerate() {
            let b = Brick::unpack(*words)?;
            for bit in 0..64 {
                if b.occupied & (1u64 << bit) == 0 {
                    continue;
                }
                let cell: [i32; 3] = std::array::from_fn(|k| b.origin[k] + ((bit >> (2 * k)) & 3));
                assert!(seen.insert(cell));
                let center = cell.map(|v| (v as f32 + 0.5) * CFG.pitch_m);
                let moved = |dx: f32| [center[0] + dx, center[1], center[2]];
                let joint = usize::from(b.bone);
                let hit = Hit {
                    key: &cluster.primitive.key,
                    revision: cluster.primitive.revision,
                    visible_slot: slot as u32,
                    entry,
                    local_brick: local as u8,
                    position_m: moved(current[joint][0][3]),
                    reversed_depth: 0.75,
                };
                let found = asset
                    .resolve(&hit, visible, resident, frame, frame + 100, pose)
                    .unwrap();
                assert_eq!(found.surface, reference[&cell]);
                assert_eq!(found.local, center);
                assert_eq!(found.previous, moved(previous[joint][0][3]));
                assert!(
                    asset
                        .resolve(&hit, visible, resident, frame, frame + 101, pose)
                        .is_none()
                );
            }
        }
    }
    assert_eq!(seen.len(), reference.len());
    Ok(())
}

#[test]
fn nanite_assembly_wind_preserves_two_species_across_slot_swaps() -> Result<()> {
    let oak = producer("oak", 1);
    let pine = producer("pine", 2);
    let broad = foliage(768, 0.49);
    let needle = foliage(112, 0.27);
    let a = Assembly::cook(0, std::slice::from_ref(&oak), &broad, CFG, 2)?;
    let b = Assembly::cook(100, std::slice::from_ref(&pine), &needle, CFG, 2)?;
    let broad_samples = sampling::surfaces(&broad, CFG)?;
    let needle_samples = sampling::surfaces(&needle, CFG)?;
    let coverage = |s: &[SurfaceVoxel]| s.iter().map(|v| v.coverage).sum::<f32>() / s.len() as f32;
    assert!(coverage(&broad_samples) > coverage(&needle_samples) && coverage(&needle_samples) > 0.);
    let clusters: Vec<_> = a.clusters().chain(b.clusters()).collect();
    let layout = Layout::pack(&clusters).unwrap();
    assert_eq!(layout.page_count(), 2);
    let mut pages = Resident::new(layout, 1);
    let both: Vec<_> = a.selection(101).chain(b.selection(101)).collect();
    assert!(
        pages
            .submit(&both, 1, 1, |_, _| panic!(
                "over budget must retain both original draws"
            ))
            .is_none()
    );
    let write = |slot: u32, words: &[u32]| {
        assert_eq!(slot, 0);
        words.len()
    };
    let old = pages
        .submit(&a.selection(102).collect::<Vec<_>>(), 2, 1, write)
        .unwrap();
    check(&a, &broad_samples, &old, &pages.pages(), 2)?;
    assert!(
        pages
            .submit(&b.selection(103).collect::<Vec<_>>(), 3, 0, |_, _| panic!())
            .is_none()
    );
    assert!(
        pages
            .submit(
                &b.selection(104).collect::<Vec<_>>(),
                4,
                1,
                |_, words| words.len() - 1
            )
            .is_none()
    );
    assert!(pages.pages()[0].words.is_empty());
    let new = pages
        .submit(&b.selection(105).collect::<Vec<_>>(), 5, 1, write)
        .unwrap();
    check(&b, &needle_samples, &new, &pages.pages(), 5)?;
    assert_ne!(old[0].page, new[0].page);
    let returned = pages
        .submit(&a.selection(106).collect::<Vec<_>>(), 6, 1, write)
        .unwrap();
    assert_ne!(old[0].generation, returned[0].generation);
    check(&a, &broad_samples, &returned, &pages.pages(), 6)?;
    let stale = Hit {
        key: &oak.key,
        revision: oak.revision,
        visible_slot: 0,
        entry: old[0],
        local_brick: 0,
        position_m: [0.5 * CFG.pitch_m; 3],
        reversed_depth: 0.5,
    };
    assert!(lookup(&stale, &oak, &old, &[], &pages.pages()).is_none());
    eprintln!(
        "wind: broad {} samples {:.4} mean coverage, needle {} samples {:.4}, 2 pages, 1 slot",
        broad_samples.len(),
        coverage(&broad_samples),
        needle_samples.len(),
        coverage(&needle_samples)
    );
    Ok(())
}

#[test]
fn nanite_assembly_rejects_wrong_roles_joints_and_duplicate_faces() {
    let p = producer("test", 4);
    let mut triangles = foliage(2, 0.4);
    let cook = |t: &[Triangle]| Assembly::cook(0, std::slice::from_ref(&p), t, CFG, 2);
    assert!(cook(&triangles).is_ok());
    triangles[1].material = 4;
    assert!(cook(&triangles).is_err());
    triangles[1].material = 3;
    triangles[1].joints[2] = 2;
    assert!(cook(&triangles).is_err());
    triangles[1].joints[2] = 1;
    triangles[1].source_triangle = 0;
    assert!(cook(&triangles).is_err());
}

#[test]
fn assembly_instances_share_samples_and_keep_their_own_materials() -> Result<()> {
    let mut first = producer("canopy", 1);
    let triangles = foliage(47, 0.45);
    let a = Assembly::cook(0, &[first.clone()], &triangles, CFG, 2)?;
    first.scene_id += 10;
    first.key.object += 100;
    first.resolved_material += 12;
    let b = Assembly::instance(100, &[first.clone()], a.geometry().clone())?;
    assert!(Arc::ptr_eq(a.geometry(), b.geometry()));
    let original = sampling::surfaces(&triangles, CFG)?;
    let mut bound = vec![];
    for run in b.bindings() {
        assert_eq!(run.cluster.primitive, &first);
        let mut matched = run.samples();
        let mut attribute = run.first_attribute;
        for &words in run.cluster.bricks {
            let brick = Brick::unpack(words)?;
            assert_eq!(usize::from(brick.first), attribute);
            for _ in 0..brick.occupied.count_ones() {
                let sample = matched.next().unwrap();
                assert_eq!(sample.cell.bone, brick.bone);
                assert_eq!(brick.vertex(sample.cell.position), Some(attribute));
                bound.push(*sample);
                attribute += 1;
            }
        }
        assert!(matched.next().is_none());
    }
    bound.sort_by_key(|s| s.cell.position);
    let mut ordered = original;
    ordered.sort_by_key(|s| s.cell.position);
    assert_eq!(bound, ordered);
    let layout = Layout::pack(&a.clusters().chain(b.clusters()).collect::<Vec<_>>()).unwrap();
    let mut resident = Resident::new(layout, 1);
    let visible = resident
        .submit(
            &a.selection(19).chain(b.selection(20)).collect::<Vec<_>>(),
            40,
            1,
            |_, w| w.len(),
        )
        .unwrap();
    assert!(
        visible
            .iter()
            .any(|e| e.scene_id == first.scene_id && e.deformation_key == 20)
    );
    assert!(
        visible
            .iter()
            .any(|e| e.scene_id != first.scene_id && e.deformation_key == 19)
    );
    for bad in [
        Primitive {
            revision: [4; 32],
            ..first.clone()
        },
        Primitive {
            rigid: true,
            ..first.clone()
        },
        Primitive {
            original_material: 0,
            ..first.clone()
        },
    ] {
        assert!(Assembly::instance(0, &[bad], a.geometry().clone()).is_err());
    }
    Ok(())
}
