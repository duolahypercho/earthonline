//! Survey model slots use the dense order from the generator's manifest.
//! They follow the optional Arbor slots, but precede Arbor in the mesh buffers
//! because only Arbor's last run of meshes uses the leaf-card PBR pipeline.

use super::{LibExtras, Out, SURVEY_BASE, TREE_MID_END_M, TREE_NEAR_M, tree_mesh};
use crate::props_lib::{ALBEDO_RES, AUX_RES, BIG_RES, GpuPropModel, LODS, NONE, P_BIG, P_CUT, P_GLB_MAPS, P_LEAF, P_TEX, PropMaterial, decode_png, dilate_colour, push_mat};
use anyhow::{Context, Result, ensure};
use eo_props::{eztree::{AtlasRect, EzMesh}, survey_models::{SurveyModel, stem}};
use std::path::Path;

pub(crate) const SPRAY_PROVENANCE: &str = include_str!("../../../../public/assets/vegetation/survey-sprays-v1.provenance.json");
const SPRAY_PATH: &str = "public/assets/vegetation/survey-sprays-v1.png";
pub(crate) const SPRAY_LAYER: usize = 3; // after vegetation, sign faces and printed faces
const SPRAY_FLAGS: u32 = P_TEX | P_BIG | P_CUT | P_LEAF;

pub(crate) fn has_sprays(layers: &[Vec<u8>], materials: &[PropMaterial]) -> bool {
    layers.get(SPRAY_LAYER).is_some_and(|a| a.len() == (BIG_RES * BIG_RES * 4) as usize)
        && materials.iter().any(|m| m.layer == SPRAY_LAYER as i32 && m.flags & SPRAY_FLAGS == SPRAY_FLAGS)
}

// Check the source on warm loads too, without decoding pixels or generating any trees.
pub(crate) fn read_sprays(repo: &Path) -> Result<Vec<u8>> {
    let bytes = std::fs::read(repo.join(SPRAY_PATH)).context(SPRAY_PATH)?;
    verify_sprays(&bytes).context(SPRAY_PATH)?;
    Ok(bytes)
}

fn verify_sprays(bytes: &[u8]) -> Result<()> {
    let provenance: serde_json::Value = serde_json::from_str(SPRAY_PROVENANCE)?;
    ensure!(provenance["width"] == BIG_RES && provenance["height"] == BIG_RES, "survey spray atlas dimensions disagree with provenance");
    let sha = provenance["sha256"].as_str().context("missing survey atlas SHA-256")?;
    ensure!(eo_assets::glb::sha256_hex(bytes) == sha, "survey spray atlas SHA-256 mismatch");
    let reader = png::Decoder::new(std::io::Cursor::new(bytes)).read_info()?;
    let info = reader.info();
    ensure!(info.width == BIG_RES && info.height == BIG_RES, "expected {BIG_RES} by {BIG_RES} survey spray atlas");
    ensure!(info.color_type == png::ColorType::Rgba && info.bit_depth == png::BitDepth::Eight, "survey spray atlas must be RGBA8");
    Ok(())
}

fn append_sprays(big_layers: &mut Vec<Vec<u8>>, bytes: &[u8], mut leaf: PropMaterial) -> Result<PropMaterial> {
    ensure!(big_layers.len() == SPRAY_LAYER, "unexpected survey spray layer index");
    let (_, _, mut rgba) = decode_png(bytes)?;
    dilate_colour(&mut rgba, BIG_RES as usize, 16);
    big_layers.push(rgba);
    leaf.layer = SPRAY_LAYER as i32;
    // The legacy vegetation atlas may have been unavailable. These leaves have their own.
    leaf.flags |= SPRAY_FLAGS;
    Ok(leaf)
}

/// (`--species-bark`) Each survey model's wood material.
pub(crate) struct Barks {
    /// The vegetation atlas's bark cell, which carries the wood's coordinates.
    cell: AtlasRect,
    materials: Vec<u32>,
}

/// One bark class's maps as a kit layer, each file checked against its digest.
fn bark_layer(repo: &Path, class: &stem::BarkClass) -> Result<[Vec<u8>; 3]> {
    let read = |file: &str, sha: &str, res: u32| -> Result<Vec<u8>> {
        let path = repo.join(stem::DIR).join(file);
        let bytes = std::fs::read(&path).with_context(|| path.display().to_string())?;
        ensure!(eo_assets::glb::sha256_hex(&bytes) == sha, "{file}: bark map SHA-256 mismatch");
        let (w, h, rgba) = decode_png(&bytes)?;
        ensure!(w == res as usize && h == res as usize, "{file}: expected {res} px, found {w} by {h}");
        Ok(rgba)
    };
    let albedo = read(&class.albedo, &class.albedo_sha256, ALBEDO_RES)?;
    let mut normal = read(&class.normal_rough, &class.normal_rough_sha256, AUX_RES)?;
    // glTF's packing: occlusion, roughness, metalness; alpha marks a layer that has landed
    let orm = normal.chunks_exact(4).flat_map(|p| [255, p[3], 0, 255]).collect();
    normal.chunks_exact_mut(4).for_each(|p| p[3] = 255);
    Ok([albedo, normal, orm])
}

/// A layer for each scan in use, a material for each colour it is drawn in.
fn bark_materials(out: &mut Out, repo: &Path, models: &[SurveyModel], cell: AtlasRect) -> Result<Barks> {
    let mut layers = std::collections::HashMap::new();
    let mut made = std::collections::HashMap::new();
    let mut materials = Vec::with_capacity(models.len());
    for model in models {
        let bark = stem::for_row(model.row)?;
        let class = &stem::classes()[bark.class];
        let layer = match layers.get(&bark.class) {
            Some(&layer) => layer,
            None => {
                out.layers.push(bark_layer(repo, class)?);
                let layer = out.layers.len() as i32 - 1;
                layers.insert(bark.class, layer);
                layer
            }
        };
        let key = (bark.class, bark.colour.map(f32::to_bits));
        let material = *made.entry(key).or_insert_with(|| {
            let m = push_mat(out.materials, [255; 3], 1.0, 1.0, P_TEX | P_GLB_MAPS, layer);
            // the species' mean colour over the scan's own, both linear
            out.materials[m as usize].base = std::array::from_fn(|k| if k < 3 { bark.colour[k] / class.mean_linear[k] } else { 1.0 });
            m
        });
        materials.push(material);
    }
    out.sources.push(format!("survey bark: {} scans, {} materials", layers.len(), made.len()));
    Ok(Barks { cell, materials })
}

/// Point a model's wood at its bark: its layer coordinates, and white so the
/// material alone colours it.
fn bark_wood(out: &mut Out, start: usize, mesh: &EzMesh, cell: AtlasRect, material: u32) {
    for (k, v) in out.b.v[start..].iter_mut().enumerate() {
        if mesh.part[k] == 0 {
            v.material = material;
            v.uv = stem::layer_uv(cell, mesh.uvs[k]).map(|t| (t * 65535.0).round() as u16);
            v.color = [255, 255, 255, v.color[3]];
        }
    }
}

pub(crate) fn cook(out: &mut Out, extras: &LibExtras, m_bark: u32, m_leaf: u32, repo: &Path, big_layers: &mut Vec<Vec<u8>>) -> Result<()> {
    let models = eo_props::survey_models::models()?;
    // Use the same luminance-normalised atlas path as the flora meshes.
    // The vertex colour now carries a species colour in linear space.
    let m_leaf = if eo_props::survey_models::natural_leaves() {
        let mut m = append_sprays(big_layers, &read_sprays(repo)?, out.materials[m_leaf as usize])?;
        m.params[3] = super::vegetation_models::SPRIG_LUMINANCE.recip();
        // The leaf path has no normal map. Its z parameter carries a
        // transmission multiplier, indexed by the generator's leaf habit.
        let first = out.materials.len() as u32;
        for (rough, through) in [(0.66, 0.51), (0.51, 0.77), (0.57, 0.93), (0.61, 1.06)] {
            m.params[0] = rough;
            m.params[2] = through;
            out.materials.push(m);
        }
        first
    } else {
        m_leaf
    };
    let barks = if stem::species_bark() && eo_props::survey_models::natural_leaves() {
        Some(bark_materials(out, repo, models, eo_props::eztree::EzData::get()?.bark)?)
    } else {
        None
    };
    let close = eo_props::survey_models::leaf_geometry().then(eo_props::survey_models::close_meshes).transpose()?;
    let fits = (super::tree_volume::enabled() && eo_props::survey_models::natural_leaves() && eo_props::survey_models::leaf_shapes::measured())
        .then(|| super::tree_volume::Fit::survey(&big_layers[SPRAY_LAYER]));
    append(out, extras, m_bark, m_leaf, barks.as_ref(), models, close, fits.as_ref())
}

pub(crate) const CLOSE_EDGE_M: f32 = 12.0;
const CAMERA_ONLY: u32 = 1; // props_cull.wgsl, PrModel.casts.w


// A blade's position relative to its bud travels in the wind word. Reserve a
// finite negative f32 range outside ordinary sway and spray weights. Nine
// signed bits per direction resolve 1 mm near the camera. Lower tiers carry
// progressively larger folded proxies, so use a coarser unit for those.
// The model transform still applies to every branch and attachment point.
const BOX_CAST: u32 = 2;
const BOX_SCALE: [f32; 4] = [0.002, 0.003, 0.005, 0.001];
pub(crate) fn pack_bud(delta: [f32; 3], level: usize) -> Result<u32> {
    let mut packed = 0xc0000000u32 | ((level as u32) << 27);
    for (axis, value) in delta.into_iter().enumerate() {
        let q = (value / BOX_SCALE[level]).round();
        ensure!((-255.0..=255.0).contains(&q), "blade exceeds offset range at level {level}");
        packed |= ((q as i32 + 256) as u32) << (axis * 9);
    }
    Ok(packed)
}

/// Reject a partial or mismatched cached library before binding any close mesh.
pub(crate) fn complete_close_slots(models: &[GpuPropModel], count: usize, mesh_count: usize) -> bool {
    let base = SURVEY_BASE as usize;
    count > 0 && models.get(base..base + count).is_some_and(|rows| rows.iter().all(|m| {
        matches!(m.cast[3], CAMERA_ONLY | BOX_CAST) && m.lod[2] == CLOSE_EDGE_M
            && (m.meshes[3] as usize) < mesh_count && !m.meshes[..3].contains(&m.meshes[3])
    }))
}

pub(crate) fn append(
    out: &mut Out, extras: &LibExtras, m_bark: u32, m_leaf: u32, barks: Option<&Barks>, models: &[SurveyModel],
    mut close: Option<impl Iterator<Item = Result<(usize, EzMesh)>>>,
    fits: Option<&[super::tree_volume::Fit; 15]>,
) -> Result<()> {
    let base = SURVEY_BASE as usize;
    ensure!(out.models.len() <= base, "survey tree slots overlap existing props");
    ensure!(!models.is_empty(), "survey tree library is empty");
    let end = base + models.len();
    out.models.resize(end, GpuPropModel { meshes: [NONE; 4], ..Default::default() });
    let far = if extras.tree_crowns { crate::hlod_trees::CROWN_FAR_M } else { 360.0 };
    let first_mesh = out.meshes.len();
    let box_row = eo_props::survey_models::botanical_box()
        .then(eo_props::survey_models::brisbane_box_row).transpose()?;
    for (i, model) in models.iter().enumerate() {
        // The iterator owns at most the current row's close mesh. Pack it
        // directly into the shared buffers, then release its CPU geometry.
        let close_mesh = if let Some(iter) = &mut close {
            let (row, mesh) = iter.next().context("missing survey close mesh")??;
            ensure!(row == model.row && model.transmission_class != 0, "unexpected survey close mesh for row {row}");
            Some(mesh)
        } else {
            None
        };
        let botanical = box_row == Some(model.row) && close_mesh.is_some();
        // (`--leaf-light`) one light for all of the tree's levels, from its closest
        let light = eo_props::crown_light::enabled()
            .then(|| eo_props::crown_light::of_survey(model.row, close_mesh.as_ref().unwrap_or(&model.lods[0])))
            .flatten();
        let mut ids = [NONE; LODS + 1];
        for (lod, mesh) in model.lods.iter().chain(close_mesh.iter()).enumerate() {
            // (`--twig-groups`) the street tree's near and close meshes: cards carried on twigs
            // (opened first, so no twig is left without its leaves); the box tree's blades as they are
            let grouped = ((lod == 0 || lod == LODS) && !botanical && crate::twig_groups::on()).then(|| {
                let opened = crate::crown_rim::on().then(|| crate::crown_rim::open(mesh, "broadleaf"));
                crate::twig_groups::group(opened.as_ref().unwrap_or(mesh))
            });
            let twigged = grouped.is_some();
            let mesh = grouped.as_ref().unwrap_or(mesh);
            let n = mesh.positions.len();
            ensure!(
                n > 0
                    && mesh.normals.len() == n
                    && mesh.uvs.len() == n
                    && mesh.part.len() == n
                    && mesh.colors.len() == n
                    && !mesh.indices.is_empty()
                    && mesh.indices.len() % 3 == 0
                    && mesh.indices.iter().all(|&v| (v as usize) < n),
                "invalid survey tree mesh for row {} at level {lod}",
                model.row
            );
            let start = out.b.v.len();
            let leaf = m_leaf + u32::from(model.transmission_class.saturating_sub(1));
            // (`--crown-rim`) the street crown opens at its edge; the vertices stay (only
            // triangles go), so wind, light and the box tree's blade groups are as they were
            let opened = (!twigged && !botanical && crate::crown_rim::on()).then(|| crate::crown_rim::open(mesh, "broadleaf"));
            tree_mesh(&mut out.b, opened.as_ref().unwrap_or(mesh), m_bark, leaf);
            if let Some(barks) = barks {
                bark_wood(out, start, mesh, barks.cell, barks.materials[i]);
            }
            if model.transmission_class != 0 {
                // Negative weights mark the new layout for all three wind passes.
                // Match the wood bend at the same height and reserve flutter for tips.
                let h = mesh.positions.iter().map(|p| p[1]).fold(1.0f32, f32::max);
                let wood = mesh.user.wood_vertex_count as usize;
                let blade = if lod == 3 { 12 } else { 4 };
                if botanical {
                    ensure!(wood < n && (n - wood) % blade == 0, "invalid Brisbane box leaf group");
                }
                for (k, v) in out.b.v[start..].iter_mut().enumerate() {
                    if botanical && mesh.part[k] == 0 {
                        // Use the same 10 m reference at every LOD as the blade
                        // wind deformation in props_instance.wgsl.
                        let f = (mesh.positions[k][1] / eo_props::survey_models::HEIGHT).clamp(0., 1.);
                        v.pad = (0.6 * f * f).to_bits();
                    } else if mesh.part[k] != 0 {
                        let f = (mesh.positions[k][1]/h).clamp(0., 1.);
                        v.pad = if botanical {
                            ensure!(k >= wood, "unexpected blade within Brisbane box wood");
                            let bud = mesh.positions[k - (k - wood) % blade];
                            pack_bud(std::array::from_fn(|j| mesh.positions[k][j] - bud[j]), lod)?
                        } else {
                            (-1.0 - 0.6 * f * f).to_bits()
                        };
                    }
                }
            }
            if let Some(light) = &light {
                super::leaf_light::pack(&mut out.b.v[start..], mesh, light);
            }
            if let Some(fits) = fits.filter(|_| !botanical && model.transmission_class != 0) {
                let first = start + mesh.user.wood_vertex_count as usize;
                super::tree_volume::survey(&mut out.b.v[first..], fits, lod != 2);
            }
            ids[lod] = out.finish();
        }
        let id = SURVEY_BASE + i as u32;
        // pr_sphere only expands legacy IDs at runtime. Include its sway
        // factor at weather_wind_params' maximum amplitude in our radius.
        const WIND_PAD_M: f32 = 2.5 * 0.65;
        let close_edge = if close_mesh.is_some() { CLOSE_EDGE_M } else { 0.0 };
        let (center, radius) = out.sphere(&ids[..LODS + usize::from(close_mesh.is_some())]);
        out.models[id as usize] = GpuPropModel {
            meshes: ids,
            lod: [TREE_NEAR_M, TREE_MID_END_M, close_edge, far],
            center, radius: radius + 0.15 + WIND_PAD_M,
            cast: [3, 0, 0, if botanical { BOX_CAST } else if close_mesh.is_some() { CAMERA_ONLY } else { 0 }],
        };
        if extras.tree_impostors {
            out.camera_end(id);
        }
    }
    if let Some(mut iter) = close {
        ensure!(iter.next().transpose()?.is_none(), "unexpected extra survey close mesh");
    }
    out.sources.push(format!("survey trees: {} models, {} meshes", models.len(), out.meshes.len() - first_mesh));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props_lib::{Builder, is_rt_tree_model};

    #[test]
    fn survey_sprays_verify_preserve_alpha_and_leave_other_layers_alone() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut bytes = read_sprays(&repo).unwrap();
        let (_, _, source) = decode_png(&bytes).unwrap();
        let mut layers = vec![vec![1], vec![2], vec![3]];
        let original = PropMaterial { flags: SPRAY_FLAGS, layer: 0, ..Default::default() };
        let leaf = append_sprays(&mut layers, &bytes, original).unwrap();
        assert_eq!(layers.len(), 4);
        assert_eq!(&layers[..3], &[vec![1], vec![2], vec![3]]);
        assert!(!has_sprays(&layers, &[original]));
        assert!(has_sprays(&layers, &[original, leaf]));
        assert_eq!(leaf.layer, 3);
        assert_eq!(layers[3].len(), (BIG_RES * BIG_RES * 4) as usize);
        assert!(source.iter().skip(3).step_by(4).eq(layers[3].iter().skip(3).step_by(4)));
        bytes[0] ^= 1;
        assert!(verify_sprays(&bytes).unwrap_err().to_string().contains("SHA-256 mismatch"));
    }

    #[test]
    fn species_bark_wood_takes_its_scan_and_leaves_stay() -> Result<()> {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let cell = AtlasRect { u0: 0., u1: 1., v0: 0.004, v1: 0.246 };
        let mesh = EzMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 6., 0.], [1., 6., 0.], [0., 10., 0.]],
            normals: vec![[0., 0., 1.]; 6],
            colors: vec![[0.5; 3]; 6],
            uvs: vec![[0.25, 0.125]; 6],
            part: vec![0, 0, 0, 1, 1, 1],
            indices: vec![0, 1, 2, 3, 4, 5],
            ..Default::default()
        };
        let rows = &eo_props::arbor::species::SpeciesTable::get()?.rows;
        let row = |key: &str| rows.iter().position(|s| s.key == key).unwrap();
        let models = [row("Platanus x hispanica"), row("Prunus serrulata"), row("Platanus racemosa"), row("Platanus occidentalis")]
            .map(|row| SurveyModel { row, transmission_class: 0, lods: std::array::from_fn(|_| mesh.clone()) });
        let mut out = Out {
            b: Builder::default(),
            v: &mut vec![],
            i: &mut vec![],
            meshes: &mut vec![],
            models: &mut vec![],
            materials: &mut vec![],
            layers: &mut vec![],
            sources: &mut vec![],
            missing: &mut vec![],
        };
        let barks = bark_materials(&mut out, &repo, &models, cell)?;
        // three planes share a scan and the last two its colour too; the London plane's colour was
        // measured apart, and the cherry has a scan of its own
        assert_eq!((out.layers.len(), out.materials.len()), (2, 3));
        assert_eq!(barks.materials, [0, 1, 2, 2]);
        assert_eq!(out.layers[0][0].len(), (ALBEDO_RES * ALBEDO_RES * 4) as usize);
        assert_eq!(out.layers[0][1].len(), (AUX_RES * AUX_RES * 4) as usize);
        assert_eq!(out.layers[0][2].len(), (AUX_RES * AUX_RES * 4) as usize);
        append(&mut out, &LibExtras::default(), 4, 9, Some(&barks), &models, None::<std::iter::Empty<_>>, None)?;
        let g = out.meshes[0];
        let (wood, leaf) = (out.v[g.base_vertex as usize], out.v[g.base_vertex as usize + 5]);
        assert_eq!((wood.material, leaf.material), (0, 9));
        assert_eq!(wood.color, [255; 4]);
        // 0.121 of 0.242 up the atlas cell is half way down the layer
        assert_eq!(wood.uv[0], 16384);
        assert!((i32::from(wood.uv[1]) - 32768).abs() < 4, "{}", wood.uv[1]);
        assert_ne!(leaf.color, [255; 4]);
        Ok(())
    }

    #[test]
    fn box_growth_all_levels_pack_around_their_own_buds() -> Result<()> {
        use eo_props::survey_models as trees;
        // Configure the real startup globals in a private test process so
        // other library tests can exercise the original layout concurrently.
        const CHILD: &str = "EO_TEST_BOX_GROWTH";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe()?)
                .env(CHILD, "1")
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .status()?;
            ensure!(status.success(), "growth model packing failed");
            return Ok(());
        }
        trees::configure(true, true);
        trees::set_natural_leaves(true);
        trees::set_leaf_geometry(true);
        trees::set_botanical_box(true);
        let original = trees::source_hash();
        let slot = trees::index(trees::brisbane_box_row()?).unwrap();
        let previous = &trees::models()?[slot];
        trees::set_box_growth(true);
        assert_ne!(original, trees::source_hash());
        let grown = &trees::models()?[slot];
        assert_eq!(grown.row, previous.row);
        assert_ne!(grown.lods[0].positions, previous.lods[0].positions);
        let (row, close) = trees::close_meshes()?.nth(slot).unwrap()?;
        assert_eq!(row, grown.row);
        assert!(close.triangles() < 100_000);
        for (level, mesh) in grown.lods.iter().chain([&close]).enumerate() {
            let wood = mesh.user.wood_vertex_count as usize;
            let stride = if level == 3 { 12 } else { 4 };
            assert!(wood > 0 && wood < mesh.positions.len());
            assert!(mesh.part[..wood].iter().all(|&part| part == 0));
            assert!(mesh.part[wood..].iter().all(|&part| part != 0));
            let groups = mesh.positions[wood..].chunks_exact(stride);
            assert!(groups.remainder().is_empty());
            for group in groups {
                for p in group {
                    let delta = std::array::from_fn(|j| p[j] - group[0][j]);
                    let bits = pack_bud(delta, level)?;
                    for j in 0..3 {
                        let offset = (((bits >> (9 * j)) & 511) as f32 - 256.) * BOX_SCALE[level];
                        assert!((offset - delta[j]).abs() <= 0.501 * BOX_SCALE[level]);
                    }
                }
            }
        }
        trees::set_box_growth(false);
        assert_eq!(trees::source_hash(), original);
        assert!(std::ptr::eq(&trees::models()?[slot], previous));
        Ok(())
    }

    #[test]
    fn botanical_box_leaf_attachment_survives_nonuniform_placement() {
        let delta = [-0.073, 0.038, 0.132];
        for (level, unit) in BOX_SCALE.into_iter().enumerate() {
            let w = pack_bud(delta, level).unwrap();
            assert!(f32::from_bits(w).is_finite() && f32::from_bits(w) <= -2.0);
            assert_eq!((w >> 27) & 3, level as u32);
            for (j, scale) in [0.4, 1.2, 1.8].into_iter().enumerate() {
                let offset = (((w >> (9 * j)) & 511) as f32 - 256.) * unit;
                let placed = delta[j] * scale + offset * (1.0 - scale);
                assert!((placed - delta[j]).abs() < unit * 0.51);
            }
        }
        assert!(pack_bud([0.32; 3], 3).is_err());
    }

    #[test]
    fn survey_trees_keep_dense_slots_cutouts_wind_and_handoff() {
        let mesh = EzMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 6., 0.], [1., 6., 0.], [0., 10., 0.]],
            normals: vec![[0., 0., 1.]; 6],
            colors: vec![[0.45, 0.6, 1.]; 6],
            uvs: vec![[0.25, 0.75]; 6],
            part: vec![0, 0, 0, 1, 1, 1],
            indices: vec![0, 1, 2, 3, 4, 5],
            ..Default::default()
        };
        let models = [7, 390].map(|row| SurveyModel { row, transmission_class: 0, lods: std::array::from_fn(|_| mesh.clone()) });
        let mut out = Out {
            b: Builder::default(),
            v: &mut vec![],
            i: &mut vec![],
            meshes: &mut vec![],
            models: &mut vec![],
            materials: &mut vec![],
            layers: &mut vec![],
            sources: &mut vec![],
            missing: &mut vec![],
        };
        let flags = LibExtras { tree_impostors: true, tree_crowns: true, ..Default::default() };
        append(&mut out, &flags, 4, 9, None, &models, None::<std::iter::Empty<_>>, None).unwrap();
        assert_eq!(out.meshes.len(), 6);
        assert_eq!(out.models.len(), SURVEY_BASE as usize + 2);
        assert_eq!(out.models[SURVEY_BASE as usize - 1].meshes, [NONE; 4]);
        let m = out.models[SURVEY_BASE as usize + 1];
        assert_eq!(m.meshes, [3, 4, 5, NONE]);
        assert_eq!(m.cast, [3, 0, 1, 0]);
        assert!(m.radius >= 5.0 + 2.5 * 0.65);
        assert_eq!(m.lod, [TREE_NEAR_M, TREE_MID_END_M, 0., crate::hlod_trees::CROWN_FAR_M]);
        assert!(is_rt_tree_model(SURVEY_BASE + 1));
        let g = out.meshes[m.meshes[1] as usize];
        assert_eq!((g.count, g.cut_count), (3, 3));
        let stem = out.v[g.base_vertex as usize];
        let leaf = out.v[g.base_vertex as usize + 5];
        assert_eq!((stem.material, leaf.material), (4, 9));
        assert_eq!((f32::from_bits(stem.pad), f32::from_bits(leaf.pad)), (0., 1.));
        assert_eq!(leaf.uv, [16384, 16384]);
        assert!(leaf.color[0] < leaf.color[1] && leaf.color[1] < leaf.color[2]);
        assert!(!complete_close_slots(out.models, 2, out.meshes.len()));

        let natural = [7, 390].map(|row| SurveyModel { row, transmission_class: 2, lods: std::array::from_fn(|_| mesh.clone()) });
        let mut close = mesh.clone();
        close.positions[4][0] = 12.;
        let stream = natural.iter().map(|m| Ok((m.row, close.clone())));
        out.models.clear();
        append(&mut out, &flags, 4, 9, None, &natural, Some(stream), None).unwrap();
        assert!(complete_close_slots(out.models, 2, out.meshes.len()));
        assert!(!complete_close_slots(out.models, 3, out.meshes.len()));
        assert!(!complete_close_slots(out.models, 2, out.meshes.len() - 1));
        let m = out.models[SURVEY_BASE as usize + 1];
        assert_eq!(m.meshes, [10, 11, 12, 13]);
        assert_eq!(m.cast, [3, 0, 1, CAMERA_ONLY]);
        assert_eq!(m.lod, [TREE_NEAR_M, TREE_MID_END_M, 12., crate::hlod_trees::CROWN_FAR_M]);
        for p in &close.positions {
            let d = (0..3).map(|k| (p[k]-m.center[k]).powi(2)).sum::<f32>().sqrt();
            assert!(d + 2.5 * 0.65 <= m.radius);
        }
        let last = out.meshes[13];
        assert_eq!((last.count, last.cut_count), (3, 3));
        let v = &out.v[last.base_vertex as usize..];
        assert_eq!((v[0].material, v[5].material), (4, 10));
        assert_eq!((f32::from_bits(v[0].pad), f32::from_bits(v[5].pad)), (0., -1.6));
        out.models.clear();
        assert!(append(&mut out, &flags, 4, 9, None, &natural, Some(std::iter::once(Ok((390, close)))), None).is_err());
    }
}
