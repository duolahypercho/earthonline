use super::*;
use crate::cluster_draw::brick::trace_source::{TraceSource, plan::Plan, tests::library};
use crate::rigid_vegetation::source::{SURVEY_ROW, VerifiedFig};
use anyhow::{Context, Result};
use glam::Vec3;

fn instance() -> RtPropInstance {
    RtPropInstance {
        orientation: Default::default(),
        model: 14,
        pos: [3., -1., 2.],
        yaw: 0.77,
        scale: [0.96, 0.68, 0.62],
        color: [0.5, 0.4, 0.3],
        variant: 1,
    }
}

fn transform(rows: &[f32], p: Vec3) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|i| {
        let r = &rows[i * 4..][..4];
        r[0] * p.x + r[1] * p.y + r[2] * p.z + r[3]
    }))
}

#[test]
fn nonuniform_world_transform_follows_the_joint() {
    let p = instance();
    let world = prop_transform_3x4(p.pos, p.yaw, p.scale);
    let shoot = [[0., -1., 0., 1.2], [1., 0., 0., 2.3], [0., 0., 1., 0.4]];
    let joined = compose(world, &shoot);
    for v in [
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        Vec3::new(2.8, 4.1, 0.4),
    ] {
        let expected = transform(&world, transform(shoot.as_flattened(), v));
        assert!(transform(&joined, v).distance(expected) < 2e-6);
    }
}

#[test]
fn owner_is_unique_and_must_survive_the_ranked_cut() {
    let p = instance();
    let owner = Some((73, p));
    let other = RtPropInstance { model: 2, ..p };
    let mut moved = p;
    moved.pos[0] += 0.001;
    assert_eq!(ranked_owner(14, owner, &[other, p]), owner);
    for ranked in [&[other][..], &[p, p], &[p, moved], &[moved], &[]] {
        assert!(ranked_owner(14, owner, ranked).is_none());
    }
    assert!(ranked_owner(14, Some((73, other)), &[other, p]).is_none());
    assert!(ranked_owner(14, None, &[p]).is_none());
}

#[test]
fn complete_admission_and_retirement_override_the_tlas_gap() {
    let mut b = Binding::default();
    let p = instance();
    assert!(b.sync(Some((10, p))));
    assert!(b.transition(false)); // upload incomplete
    assert_eq!(b.generation, 0);
    assert!(b.transition(true));
    assert_eq!(b.generation, 1);
    assert!(!b.sync(Some((10, p))));
    assert!(!b.transition(true));
    assert!(b.sync(Some((11, p))));
    assert!(b.transition(true));
    assert_eq!(b.generation, 2);
    b.dirty = true;
    assert!(b.transition(true));
    assert!(b.transition(false)); // invalidated pages
    assert!(!b.transition(false));
    assert_eq!(b.generation, 4);
    assert!(b.transition(true)); // resident again
    assert!(b.sync(None));
    assert!(b.transition(false));
    assert_eq!(b.generation, 6);
    assert!(!b.active);
}

#[test]
#[ignore = "requires the optional verified fig set, CPU only"]
fn posed_ranges_preserve_source_faces_and_registered_materials() -> Result<()> {
    let fig = VerifiedFig::load()?.context("missing fig")?;
    let donor = crate::props_lib2::SURVEY_BASE
        + eo_props::survey_models::index(SURVEY_ROW).context("missing donor")? as u32;
    let mut lib = library(donor as usize);
    lib.admit_fig(
        &fig,
        &wgpu::Limits::default(),
        crate::props::INSTANCE_CAPACITY,
    )?;
    let source = TraceSource::new(&lib)?;
    let expected = Plan::new(&source)?;
    let layout = layout::Layout::new(source)?;
    assert_eq!(layout.groups.len(), 541);
    assert_eq!(layout.parts.len(), 2162);
    assert_eq!(layout.vertex_order.len(), 612_947);
    assert_eq!(layout.refresh, 1238);
    assert_eq!(layout.source_triangles, expected.source_triangles);
    assert_eq!(layout.groups[0].triangles, 1046);
    assert_eq!(
        layout.groups[1..].iter().map(|g| g.triangles).sum::<u32>(),
        639_390
    );
    let mut corners = 0;
    for (i, g) in layout.groups.iter().enumerate() {
        assert_eq!(g.joint, expected.groups[i].joint);
        for p in &layout.parts[g.parts.clone()] {
            assert_eq!(p.material, layout.materials[p.role as usize]);
            let start = p.first_vertex as usize - layout::VERTEX / 5;
            let first = p.first_index as usize - layout::INDEX;
            assert_eq!(first, corners);
            let end = first + p.size.index_count.unwrap() as usize;
            for k in first..end {
                let local = layout.indices[k];
                assert!(local < p.size.vertex_count);
                assert_eq!(
                    layout.vertex_order[start + local as usize],
                    expected.indices[k]
                );
            }
            corners = end;
        }
    }
    assert_eq!(corners, 640_436 * 3);
    eprintln!(
        "posed ray layout: {} BLASes, {} descriptors, {corners} corners, {} bytes including existing tables",
        layout.groups.len(),
        layout.parts.len(),
        TOTAL_WORDS * 4
    );
    Ok(())
}
