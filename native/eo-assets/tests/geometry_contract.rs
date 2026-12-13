//! Check the data actually shipped, including new families without a manifest-specific test.
//! No scene, GPU, model cache or background asset download is needed.
use anyhow::{Context, Result, ensure};
use eo_data::external;
use glam::{DVec2, DVec3};
use gltf::{Semantic, mesh::Mode};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Default, Debug)]
struct Coverage {
    meshes: usize,
    primitives: usize,
    normal_mapped: usize,
    palette_swatches: usize,
    zero_area: usize,
    morph_attributes: usize,
    motion_only: usize,
    compressed: usize,
}

// build-boats-v1.py::_tiles and build-boat-interiors.py::close_materials:
// fittings sample a constant colour at one tile centre per face in the shared atlas.
// A collapsed chart at an arbitrary point or along a line is not such a swatch.
fn palette_centre([u, v]: [f32; 2]) -> bool {
    (0.0..1.0).contains(&u) && (u * 8.).fract() == 0.5 && matches!(v, 0.625 | 0.75 | 0.875 | 0.96875)
}

fn finite<const N: usize>(rows: &[[f32; N]], count: usize, semantic: &str) -> Result<()> {
    ensure!(rows.len() == count, "{semantic}: expected {count} values, got {}", rows.len());
    if let Some(i) = rows.iter().position(|v| !v.iter().all(|x| x.is_finite())) {
        anyhow::bail!("{semantic}: non-finite vertex {i}");
    }
    Ok(())
}

// Existing vehicle exports contain twelve collapsed mirror parts. They are
// tracked by the file, mesh, primitive, material and exact stream dimensions.
// A correction needs no exception, and another collapsed part must fail.
fn known_empty_part(path: &Path, mesh: &gltf::Mesh<'_>, p: &gltf::Primitive<'_>) -> bool {
    let vertices = p.get(&Semantic::Positions).map(|a| a.count());
    let indices = p.indices().map(|a| a.count());
    let shape = (mesh.index(), mesh.name(), p.index(), p.material().name(), vertices, indices);
    let file = |name| path.ends_with(Path::new("public/assets/vehicles").join(name));
    match shape {
        (181, Some("Mirror_L_Stalk"), 0, Some("VehicleTrimBlack"), Some(30), Some(168)) |
        (193, Some("Mirror_R_Stalk"), 0, Some("VehicleTrimBlack"), Some(30), Some(168)) => file("fleet-v3/coupe-lod0.glb"),
        (74, Some("Mirror_L_Stalk.002"), 0, Some("VehicleTrimBlack"), Some(30), Some(168)) |
        (86, Some("Mirror_R_Stalk.002"), 0, Some("VehicleTrimBlack"), Some(30), Some(168)) => file("fleet-v3/coupe-lod1.glb"),
        (202, Some("Mirror_L_Stalk"), 0, Some("VehicleTrimBlack"), Some(30), Some(168)) |
        (217, Some("Mirror_R_Stalk"), 0, Some("VehicleTrimBlack"), Some(30), Some(168)) => file("fleet-v3/wagon-lod0.glb"),
        (113, Some("Mirror_L_Stalk.002"), 0, Some("VehicleTrimBlack"), Some(30), Some(168)) |
        (127, Some("Mirror_R_Stalk.002"), 0, Some("VehicleTrimBlack"), Some(30), Some(168)) => file("fleet-v3/wagon-lod1.glb"),
        (1, Some("Door_FL"), 4, Some("VehicleMirror"), Some(82), Some(240)) |
        (2, Some("Door_FR"), 4, Some("VehicleMirror"), Some(82), Some(240)) =>
            file("studio-cars/compactHatchSport-lod0.glb") || file("studio-cars/sedanLuxe-lod0.glb"),
        _ => false,
    }
}

fn validate_primitive(
    p: gltf::Primitive<'_>,
    bin: &[u8],
    tally: &mut Coverage,
    raw_source: bool,
    known_empty: impl FnOnce(&gltf::Primitive<'_>) -> bool,
) -> Result<()> {
    // Raw modelling sources can contain linework. The runtime cooker accepts only triangle lists.
    let mode = p.mode();
    ensure!(mode == Mode::Triangles || (raw_source && mode == Mode::Lines), "unsupported primitive mode {mode:?}");
    let read = p.reader(|buf| match buf.source() {
        gltf::buffer::Source::Bin => Some(bin),
        _ => None,
    });
    let positions: Vec<_> = read.read_positions().context("unreadable POSITION")?.collect();
    let count = p.get(&Semantic::Positions).context("missing POSITION")?.count();
    ensure!(count > 0, "empty POSITION");
    finite(&positions, count, "POSITION")?;

    let material = p.material();
    let mapped_set = material.normal_texture().map(|texture| texture.tex_coord());
    let pbr = material.pbr_metallic_roughness();
    for (slot, set) in [
        ("baseColorTexture", pbr.base_color_texture().map(|t| t.tex_coord())),
        ("metallicRoughnessTexture", pbr.metallic_roughness_texture().map(|t| t.tex_coord())),
        ("normalTexture", mapped_set),
        ("occlusionTexture", material.occlusion_texture().map(|t| t.tex_coord())),
        ("emissiveTexture", material.emissive_texture().map(|t| t.tex_coord())),
    ] {
        if let Some(set) = set {
            ensure!(p.get(&Semantic::TexCoords(set)).is_some(), "{slot} needs TEXCOORD_{set}");
        }
    }
    let mut mapped_uv = None;
    let mut normals = None;
    let mut tangents = None;
    for (semantic, accessor) in p.attributes() {
        ensure!(accessor.count() == count, "{semantic:?}: attribute count differs from POSITION");
        match semantic {
            Semantic::Normals => {
                // The cooker supplies a fallback direction for finite zero vectors.
                let values: Vec<_> = read.read_normals().context("unreadable NORMAL")?.collect();
                finite(&values, count, "NORMAL")?;
                normals = Some(values);
            }
            Semantic::Tangents => {
                let values: Vec<_> = read.read_tangents().context("unreadable TANGENT")?.collect();
                finite(&values, count, "TANGENT")?;
                for (i, &[x, y, z, w]) in values.iter().enumerate() {
                    ensure!(w.abs() == 1. && [x, y, z] != [0.; 3], "invalid TANGENT frame at vertex {i}");
                }
                tangents = Some(values);
            }
            Semantic::TexCoords(set) => {
                let uv: Vec<_> = read.read_tex_coords(set).context("unreadable TEXCOORD")?.into_f32().collect();
                finite(&uv, count, &format!("TEXCOORD_{set}"))?;
                if Some(set) == mapped_set {
                    mapped_uv = Some(uv);
                }
            }
            _ => {}
        }
    }
    if let (Some(ns), Some(ts)) = (normals, tangents) {
        for (i, (normal, [x, y, z, _])) in ns.into_iter().zip(ts).enumerate() {
            let n = DVec3::from(normal.map(f64::from));
            let t = DVec3::from([x, y, z].map(f64::from));
            ensure!(n == DVec3::ZERO || n.cross(t) != DVec3::ZERO, "TANGENT parallel to NORMAL at vertex {i}");
        }
    }
    for (target, (pos, normals, tangents)) in read.read_morph_targets().enumerate() {
        for (semantic, data) in [("POSITION", pos), ("NORMAL", normals), ("TANGENT", tangents)] {
            if let Some(data) = data {
                finite(&data.collect::<Vec<_>>(), count, semantic)
                    .with_context(|| format!("morph target {target}"))?;
                tally.morph_attributes += 1;
            }
        }
    }
    let idx: Vec<_> = if let Some(indices) = p.indices() {
        let values: Vec<_> = read.read_indices().context("unreadable indices")?.into_u32().map(|x| x as usize).collect();
        ensure!(values.len() == indices.count(), "truncated indices");
        values
    } else {
        (0..count).collect()
    };
    for (i, &v) in idx.iter().enumerate() {
        ensure!(v < count, "index {i} references vertex {v}, vertex count {count}");
    }

    let n = idx.len();
    tally.primitives += 1;
    if mode == Mode::Lines {
        ensure!(n >= 2 && n % 2 == 0, "invalid line element count {n}");
        return Ok(());
    }
    ensure!(n >= 3 && n % 3 == 0, "invalid triangle element count {n}");

    // One usable triangle is enough. Collapsed individual triangles occur at poles and in hidden geometry.
    let mut drawable = false;
    let mut palette = material.name() == Some("BoatAtlas");
    for &tri in idx.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|v| DVec3::from(positions[v].map(f64::from)));
        if (b - a).cross(c - a) == DVec3::ZERO {
            continue;
        }
        drawable = true;
        let Some(uv) = &mapped_uv else { return Ok(()) };
        let [a, b, c] = tri.map(|v| DVec2::from(uv[v].map(f64::from)));
        if (b - a).perp_dot(c - a) != 0.0 {
            tally.normal_mapped += 1;
            return Ok(());
        }
        palette &= a == b && a == c && palette_centre(uv[tri[0]]);
    }
    if !drawable {
        ensure!(known_empty(&p), "all triangles have zero area");
        tally.zero_area += 1;
    } else {
        ensure!(palette, "normal map has collapsed UVs on all drawable triangles");
        tally.palette_swatches += 1;
    }
    Ok(())
}

fn check_file(path: &Path, packed_set: bool, raw_source: bool, tally: &mut Coverage) -> Result<()> {
    let bytes = std::fs::read(path)?;
    let glb = gltf::binary::Glb::from_slice(&bytes)?;
    let root: gltf::json::Root = serde_json::from_slice(&glb.json)?;
    if packed_set && root.extensions_required.iter().any(|ext| ext == "EXT_meshopt_compression") {
        // These files use the decoder owned by eo-agents.
        tally.compressed += 1;
        return Ok(());
    }
    let doc = gltf::Document::from_json(root)?;
    if doc.meshes().len() == 0 {
        ensure!(doc.animations().len() > 0, "no mesh or animation");
        tally.motion_only += 1;
        return Ok(());
    }
    let bin = glb.bin.context("missing binary chunk")?;
    // Also exercise the production transform and material batching path,
    // which can expose invalid geometry even when raw attributes are finite.
    if !raw_source {
        eo_assets::glb::cook_glb(&bytes).context("runtime mesh cook")?;
    }
    for mesh in doc.meshes() {
        tally.meshes += 1;
        ensure!(mesh.primitives().len() > 0, "empty mesh {}", mesh.index());
        for (index, primitive) in mesh.primitives().enumerate() {
            validate_primitive(primitive, &bin, tally, raw_source, |p| known_empty_part(path, &mesh, p))
                .with_context(|| format!("mesh {} {:?}, primitive {index}", mesh.index(), mesh.name()))?;
        }
    }
    Ok(())
}

fn collect(dir: &Path, files: &mut BTreeSet<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| dir.display().to_string())? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            collect(&path, files)?;
        } else if path.extension().is_some_and(|s| s.eq_ignore_ascii_case("glb")) {
            files.insert(path);
        }
    }
    Ok(())
}

fn validate_library(files: BTreeSet<PathBuf>, packed_dirs: &[PathBuf], source_dir: Option<&Path>) -> Result<()> {
    let mut tally = Coverage::default();
    for path in &files {
        let raw_source = source_dir.is_some_and(|dir| path.starts_with(dir));
        check_file(path, packed_dirs.iter().any(|dir| path.starts_with(dir)), raw_source, &mut tally)
            .with_context(|| path.display().to_string())?;
    }
    eprintln!("{} GLBs: {tally:?}", files.len());
    Ok(())
}

#[test]
fn shipped_geometry() -> Result<()> {
    let repo = eo_data::DataPaths::discover()?.repo_root;
    let mut files = BTreeSet::new();
    collect(&repo.join("public/assets"), &mut files)?;
    ensure!(!files.is_empty(), "no shipped GLBs found");
    validate_library(files, &[], None)
}

#[test]
fn installed_optional_geometry() -> Result<()> {
    let root = eo_data::DataPaths::discover()?.repo_root.join(external::DIR);
    let mut files = BTreeSet::new();
    if root.try_exists()? {
        collect(&root, &mut files)?;
    }
    let mut packed_dirs = vec![root.join(external::PEOPLE.dir), root.join(external::PEOPLE_MOTIONS.dir)];
    for set in external::ALL {
        if set.from_env() && let Some(path) = set.root() {
            collect(&path, &mut files)?;
            if set == external::PEOPLE || set == external::PEOPLE_MOTIONS {
                packed_dirs.push(path);
            }
        }
    }
    if files.is_empty() {
        eprintln!("skipped: no optional GLBs installed");
        return Ok(());
    }
    validate_library(files, &packed_dirs, Some(&root.join("sketchfab")))
}

// A single textured triangle with its normal map deliberately bound to UV set 1.
// Exercise actual accessor decoding and index lookups, without writing an asset.
fn fixture(uv: [[f32; 2]; 3], indices: &[u16], corrupt: impl FnOnce(&mut [u8])) -> Result<()> {
    let material = serde_json::json!({"normalTexture":{"index":0,"texCoord":1}});
    fixture_with(uv, indices, Mode::Triangles, material, corrupt)
}

fn fixture_with(uv: [[f32; 2]; 3], indices: &[u16], mode: Mode, material: serde_json::Value, corrupt: impl FnOnce(&mut [u8])) -> Result<()> {
    let mut bytes = Vec::new();
    for xyz in [[0_f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]] {
        bytes.extend(xyz.into_iter().flat_map(f32::to_le_bytes));
    }
    for _ in 0..3 {
        bytes.extend([0_f32, 0., 1.].into_iter().flat_map(f32::to_le_bytes));
    }
    bytes.extend(uv.into_iter().flatten().flat_map(f32::to_le_bytes));
    for _ in 0..3 {
        bytes.extend([1_f32, 0., 0., -1.].into_iter().flat_map(f32::to_le_bytes));
    }
    bytes.extend(indices.iter().copied().flat_map(u16::to_le_bytes));
    corrupt(&mut bytes);
    let doc = gltf::Document::from_json(serde_json::from_value(serde_json::json!({
        "asset": {"version":"2.0"},
        "buffers": [{"byteLength":bytes.len()}],
        "bufferViews": [
            {"buffer":0,"byteOffset":0,"byteLength":36},
            {"buffer":0,"byteOffset":36,"byteLength":36},
            {"buffer":0,"byteOffset":72,"byteLength":24},
            {"buffer":0,"byteOffset":96,"byteLength":48},
            {"buffer":0,"byteOffset":144,"byteLength":indices.len()*2}
        ],
        "accessors": [
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0.,0.,0.],"max":[1.,1.,0.]},
            {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},
            {"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"},
            {"bufferView":3,"componentType":5126,"count":3,"type":"VEC4"},
            {"bufferView":4,"componentType":5123,"count":indices.len(),"type":"SCALAR"}
        ],
        "images": [{"uri":"normal.png"}],
        "textures": [{"source":0}],
        "materials": [material],
        "meshes": [{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_1":2,"TANGENT":3},
                                   "indices":4,"material":0,"mode":mode}]}]
    }))?)?;
    let mesh = doc.meshes().next().unwrap();
    validate_primitive(mesh.primitives().next().unwrap(), &bytes, &mut Coverage::default(), false, |_| false)
}

const MIRRORED: [[f32; 2]; 3] = [[0., 0.], [-1., 0.], [0., 1.]];

#[test]
fn runtime_geometry_requires_triangle_lists() {
    for mode in [Mode::TriangleStrip, Mode::TriangleFan, Mode::Lines] {
        let indices: &[u16] = if mode == Mode::Lines { &[0, 1] } else { &[0, 1, 2] };
        let err = fixture_with(MIRRORED, indices, mode, serde_json::json!({}), |_| {}).unwrap_err();
        assert!(err.to_string().contains("unsupported primitive mode"), "{err}");
    }
}

#[test]
fn all_texture_slots_require_their_selected_coordinates() {
    use serde_json::json;
    for slot in ["baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture", "emissiveTexture"] {
        let property = json!({(slot): {"index":0}});
        let material = match slot {
            "baseColorTexture" | "metallicRoughnessTexture" => json!({"pbrMetallicRoughness":property}),
            _ => property,
        };
        let err = fixture_with(MIRRORED, &[0, 1, 2], Mode::Triangles, material, |_| {}).unwrap_err();
        assert!(err.to_string().contains(&format!("{slot} needs TEXCOORD_0")), "{err}");
    }
}

#[test]
fn mirrored_uvs_and_an_isolated_degenerate_triangle_are_valid() {
    fixture(MIRRORED, &[0, 0, 1, 0, 1, 2], |_| {}).unwrap();
}

#[test]
fn invalid_accessors_and_topology_fail_at_the_offending_element() {
    for (offset, expected) in [(0, "POSITION"), (36, "NORMAL"), (72, "TEXCOORD_1"), (96, "TANGENT")] {
        let err = fixture(MIRRORED, &[0, 1, 2], |buf| buf[offset..offset+4].copy_from_slice(&f32::NAN.to_le_bytes())).unwrap_err();
        assert!(err.to_string().contains(expected), "{err}");
    }
    let err = fixture(MIRRORED, &[0, 1, 1], |_| {}).unwrap_err();
    assert!(err.to_string().contains("zero area"), "{err}");
    let err = fixture(MIRRORED, &[0, 1, 9], |_| {}).unwrap_err();
    assert!(err.to_string().contains("vertex 9"), "{err}");
    let err = fixture(MIRRORED, &[0, 1], |_| {}).unwrap_err();
    assert!(err.to_string().contains("element count"), "{err}");
}

#[test]
fn parallel_tangent_and_normal_cannot_define_a_surface() {
    let err = fixture(MIRRORED, &[0, 1, 2], |buf| buf.copy_within(36..48, 96)).unwrap_err();
    assert!(err.to_string().contains("parallel to NORMAL at vertex 0"), "{err}");
}

#[test]
fn normal_maps_need_a_two_dimensional_chart() {
    for uv in [[[0., 0.]; 3], [[0., 0.], [1., 1.], [2., 2.]]] {
        let err = fixture(uv, &[0, 1, 2], |_| {}).unwrap_err();
        assert!(err.to_string().contains("collapsed UV"), "{err}");
    }
}
