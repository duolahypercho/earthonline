// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::library::{cook_fitted_sample, cook_lob_sample};
use crate::people::HeroModelMeta;
use std::path::PathBuf;

#[test]
fn hair24_lob_grids_preserve_winding_and_fitted_source_rows() {
    let cut = cut::styled(Style::Lob, 1698);
    assert_eq!((cut.vertices.len(), cut.triangles.len()), (24_632, 28_528));
    check_grids(cut);
}

#[test]
fn hair24_companions_keep_authored_sheets_and_fitted_source_rows() {
    let tail = cut::styled(Style::Ponytail, 1698);
    let waves = cut::styled(Style::Waves, 1698);
    assert!(tail.tied && tail.edge.is_some() && tail.portrait.is_empty());
    assert!(!waves.tied && waves.fit_edge_rows && !waves.portrait.is_empty());
    assert_ne!(tail.triangles.len(), waves.triangles.len());
    for cut in [tail, waves] {
        assert!(!cut.sheets.is_empty());
        assert!(cut.vertices.iter().all(|v| v.p.is_finite() && v.normal.is_finite()
            && v.along.is_finite() && v.uv.is_finite()));
        assert!(cut.triangles.iter().flatten().all(|&i| (i as usize) < cut.vertices.len()));
        check_grids(cut);
    }
}

fn check_grids(cut: cut::Cut) {
    let scalp = Scalp {
        center: Vec3::new(0., 1.6, 0.),
        radii: Vec3::new(0.09, 0.12, 0.10),
        atlas_min: Vec2::ZERO,
        atlas_max: Vec2::ONE,
        root: AgentVertex {
            joints: [5, 0, 0, 0],
            weights: [255, 0, 0, 0],
            tag: crate::tag_with_role(0, 0, crate::M_ROLE_HAIR),
            ..Default::default()
        },
    };
    let (vertices, extra) = cut.vertices.iter().map(|&v| scalp.vertex(v)).unzip();
    let bound = Bound {
        base: 100,
        vertices,
        extra,
        cut,
    };
    for level in 0..=3 {
        let mut tier = CookedTier::default();
        let mut sources = Vec::new();
        bound.reduced(&mut tier, level, Some(&mut sources));
        assert_eq!(tier.vertices.len(), sources.len());
        assert!(!tier.indices.is_empty());
        for (v, &src) in tier.vertices.iter().zip(&sources) {
            assert_eq!(*v, bound.vertices[(src - bound.base) as usize]);
            assert!(Vec3::from(v.pos).is_finite());
        }
        for t in tier.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(tier.vertices[t[k] as usize].pos));
            assert!((b - a).cross(c - a).length_squared() > 0.);
        }
    }
}

fn hero(lib: &Library) -> &HeroModelMeta {
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    hero_for(lib, cast.portrait_model().unwrap())
}

fn hero_for(lib: &Library, model: u32) -> &HeroModelMeta {
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    cast.validate_knee_vertices(lib).unwrap();
    lib.meta
        .hero_models
        .iter()
        .find(|h| h.model == model)
        .unwrap()
}

fn groom<'a>(lib: &'a Library, h: &HeroModelMeta) -> &'a HeroStrandGroom {
    &lib.strand_grooms[h.default_grooms[0] as usize]
}

fn surface<'a>(lib: &'a Library, h: &HeroModelMeta) -> &'a [AgentVertex] {
    let start = h.base_vertex as usize;
    &lib.vertices[start..start + h.vertex_count as usize]
}

fn check_registered(library: &Library, h: &HeroModelMeta) {
    let model = library.models[h.model as usize];
    let cast = library.meta.metahuman_actor.as_ref().unwrap();
    let vertices = surface(library, h);
    let extras = &library.hero_extra[h.base_vertex as usize..][..vertices.len()];
    assert!(
        extras
            .iter()
            .any(|v| matches!(v.attrs, [HERO_GROOM_LOCK, _, _, 0x86]))
    );
    assert!(extras.iter().any(|v| matches!(v.attrs, [0xfd, _, _, 6])));
    assert!(cast.knee_weights().count() > 0);
    let sources = cast.actor_lod1_sources(h.model).unwrap();
    for (level, &id) in model.meshes.iter().enumerate() {
        let mesh = library.meshes[id as usize];
        let start = mesh.first_index as usize;
        let ids = &library.indices[start..start + mesh.index_count as usize];
        let base = mesh.base_vertex as usize;
        let mut locks = 0;
        if level == 1 {
            // Reconstruct the exact one-bit chart repair for reduced
            // triangles from the original registers, independently of the
            // packed LOD. All remaining vertex fields must match exactly.
            for face in ids.chunks_exact(3) {
                let indices = [0, 1, 2].map(|k| face[k] as usize);
                let mut expected = indices.map(|i| vertices[sources[i] as usize]);
                if !super::super::valid_chart(expected.map(|v| v.uv)) {
                    if expected[0].uv == expected[1].uv {
                        expected[1].uv[0] ^= 1;
                    }
                    if !super::super::valid_chart(expected.map(|v| v.uv)) {
                        let axis = usize::from(expected[0].uv[0] != expected[1].uv[0]);
                        expected[2].uv[axis] ^= 1;
                    }
                }
                assert!(super::super::valid_chart(expected.map(|v| v.uv)));
                assert_eq!(indices.map(|i| library.vertices[base + i]), expected);
            }
        }
        for &i in ids {
            let v = library.vertices[base + i as usize];
            if level == 1 {
                let src = sources[i as usize] as usize;
                locks += usize::from(extras[src].attrs[0] == HERO_GROOM_LOCK);
            } else if crate::vertex_role(v.tag) == crate::M_ROLE_HAIR {
                locks += 1;
            }
            assert!(Vec3::from(v.pos).distance(Vec3::from(model.center)) <= model.radius);
        }
        assert!(locks > 0);
    }
    let g = groom(library, h);
    let lo = Vec3::from(g.aabb_min) - Vec3::splat(1e-5);
    let hi = Vec3::from(g.aabb_max) + Vec3::splat(1e-5);
    for (s, knots) in g.strands.iter().zip(g.control_verts.chunks_exact(16)) {
        let first = h.face_first_index as usize + s.tri_idx as usize * 3;
        let [a, b, c] =
            [0, 1, 2].map(|i| Vec3::from(vertices[library.indices[first + i] as usize].pos));
        let root = a * s.bary_u + b * s.bary_v + c * (1. - s.bary_u - s.bary_v);
        let x = (b - a).normalize_or(Vec3::X);
        let n = x.cross(c - a).normalize_or(Vec3::Y);
        let y = n.cross(x);
        for &[u, v, w, _] in knots {
            let p = root + x * u + y * v + n * w;
            assert!(p.cmpge(lo).all() && p.cmple(hi).all());
        }
    }
}

#[test]
#[ignore = "requires EO_GRP24B, EO_REPO_ROOT and the fitted study motion packs"]
fn hair24_styled_companions_keep_measured_identities_and_scalp_roots() -> Result<()> {
    let group = PathBuf::from(std::env::var_os("EO_GRP24B").context("supply EO_GRP24B")?);
    let repo = PathBuf::from(std::env::var_os("EO_REPO_ROOT").context("supply EO_REPO_ROOT")?);
    let actor = group.join("actor");
    let fit = group.join("fit");
    for style in [Style::Ponytail, Style::Waves] {
        let (slot, name) = style.source();
        let slots = [1, slot];
        let original = Library::cook_generated_sample(&repo)?.with_fitted_group(&actor, &fit, &slots)?;
        let cast = original.meta.metahuman_actor.as_ref().unwrap();
        let row = cast.measured_portrait(slot).unwrap().clone();
        let primary = cast.measured_portrait(1).unwrap().identity;
        assert_ne!(row.identity, primary);
        let before = hero_for(&original, row.model);
        let source = groom(&original, before);
        let roots = source.strands.clone();
        let controls = source.control_verts.clone();
        assert_eq!(row.applied_hair, "source");
        drop(original);

        let styled = Library::cook_generated_sample(&repo)?
            .with_styled_fitted_group(&actor, &fit, &slots)?;
        let cast = styled.meta.metahuman_actor.as_ref().unwrap();
        let first = cast.measured_portrait(1).unwrap();
        assert_eq!(first.identity, primary);
        assert_eq!(first.applied_hair, "lob");
        let target = cast.measured_portrait(slot).unwrap();
        assert_eq!(target.requested_hair, name);
        assert_eq!(target.applied_hair, name);
        assert_eq!(target.identity, row.identity);
        assert_eq!(target.seed, row.seed);
        assert_eq!(target.head_sha256, row.head_sha256);
        assert_eq!(target.body_sha256, row.body_sha256);
        assert_eq!(target.fit_sha256, row.fit_sha256);
        assert_eq!(target.index_sha256, row.index_sha256);
        let styled_hero = hero_for(&styled, target.model);
        let g = groom(&styled, styled_hero);
        assert_eq!(g.strands, roots);
        assert_ne!(g.control_verts, controls);
        for (old, new) in controls.chunks_exact(16).zip(g.control_verts.chunks_exact(16)) {
            assert_eq!(old[0], new[0]);
            assert!(old.iter().zip(new).all(|(a, b)| a[3] == b[3]));
        }
        check_registered(&styled, styled_hero);
    }
    Ok(())
}

#[test]
#[ignore = "requires EO_HAIR24, EO_REPO_ROOT and the fitted study motion packs"]
fn hair24_group_and_explicit_lob_register_the_same_geometry_and_groom() {
    let root = PathBuf::from(std::env::var_os("EO_HAIR24").unwrap());
    let repo = PathBuf::from(std::env::var_os("EO_REPO_ROOT").unwrap());
    let group = root.join("grp24b");
    let solo = root.join("shape24b/female");
    let source = cook_fitted_sample(&repo, &group.join("actor"), &group.join("fit"), 1).unwrap();
    let styled = cook_lob_sample(&repo, &group.join("actor"), &group.join("fit"), 1).unwrap();
    let a = hero(&source);
    let b = hero(&styled);
    let before = groom(&source, a);
    let after = groom(&styled, b);
    assert_eq!(before.strands, after.strands);
    assert_ne!(before.control_verts, after.control_verts);
    assert_ne!(before.aabb_min, after.aabb_min);
    assert_eq!(source.bones, styled.bones);
    assert_eq!(source.morph_deltas, styled.morph_deltas);
    assert_eq!(
        source
            .meta
            .metahuman_actor
            .as_ref()
            .unwrap()
            .actor_bind(a.model),
        styled
            .meta
            .metahuman_actor
            .as_ref()
            .unwrap()
            .actor_bind(b.model)
    );
    for (old, new) in before
        .control_verts
        .chunks_exact(16)
        .zip(after.control_verts.chunks_exact(16))
    {
        assert_eq!(old[0], new[0]);
        assert!(old.iter().zip(new).all(|(a, b)| a[3] == b[3]));
    }
    let layer = |h: &HeroModelMeta| h.hd_head_layer as usize;
    let old = &source.hd_heads[layer(a)];
    let new = &styled.hd_heads[layer(b)];
    assert_eq!(old.head_albedo_bc3, new.head_albedo_bc3);
    assert_eq!(old.head_normal_bc5, new.head_normal_bc5);
    assert_eq!(old.skin_aux_bc3, new.skin_aux_bc3);
    assert_eq!(old.body_albedo_bc3, new.body_albedo_bc3);
    assert_eq!(old.body_normal_bc5, new.body_normal_bc5);
    let body = |lib: &Library, h: &HeroModelMeta| {
        surface(lib, h)
            .iter()
            .filter(|v| crate::vertex_role(v.tag) != crate::M_ROLE_HAIR)
            .copied()
            .collect::<Vec<_>>()
    };
    assert_eq!(body(&source, a), body(&styled, b));
    drop(source);
    check_registered(&styled, b);
    let individual = cook_lob_sample(&repo, &solo.join("actor"), &solo.join("fit"), 1).unwrap();
    let c = hero(&individual);
    assert_eq!(surface(&styled, b), surface(&individual, c));
    assert_eq!(after.control_verts, groom(&individual, c).control_verts);
    assert_eq!(after.aabb_min, groom(&individual, c).aabb_min);
    assert_eq!(after.aabb_max, groom(&individual, c).aabb_max);
    for (&x, &y) in styled.models[b.model as usize]
        .meshes
        .iter()
        .zip(&individual.models[c.model as usize].meshes)
    {
        let x = styled.meshes[x as usize];
        let y = individual.meshes[y as usize];
        assert_eq!(x.index_count, y.index_count);
        let a = x.first_index as usize;
        let b = y.first_index as usize;
        let n = x.index_count as usize;
        assert_eq!(styled.indices[a..a + n], individual.indices[b..b + n]);
    }
}
