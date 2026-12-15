//! (`--photoreal-impostors`, off by default; `--no-photoreal-impostors`) The Photoreal Trees
//! add-on's species as the far trees' impostors: each species grown in Blender
//! (`scripts/vegetation/photoreal-export.py`) and baked by this crate's own impostor bake
//! (`examples/photoreal_impostors.rs`, `impostor_bake::bake_form_rgba` with `Leaves::Own`) into
//! its first albedo and aux levels, stored as PNGs in `public/assets/vegetation/photoreal/`
//! with their digests and dimensions in `photoreal-trees-v1.provenance.json`. Only records
//! matching a taxon in `SURVEYED` can use the extra layers. The v1 street form map remains
//! part of the offline export format.

use crate::impostor_bake::{Baked, ImpostorInfo};
use anyhow::{Context, Result, anyhow, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub mod nursery;

pub const DIR: &str = "public/assets/vegetation/photoreal";
pub const PROVENANCE: &str = "photoreal-trees-v1.provenance.json";

pub struct Photoreal {
    dir: PathBuf,
    /// The provenance file's text (the impostor cache's key covers it).
    pub provenance: String,
    json: serde_json::Value,
}

impl Photoreal {
    pub fn read(repo: &Path) -> Result<Self> {
        let dir = repo.join(DIR);
        let path = dir.join(PROVENANCE);
        let provenance = std::fs::read_to_string(&path).with_context(|| path.display().to_string())?;
        let json = serde_json::from_str(&provenance).with_context(|| path.display().to_string())?;
        Ok(Photoreal { dir, provenance, json })
    }

    /// Legacy form labels recorded by the v1 exporter.
    pub fn street_forms(&self) -> BTreeMap<String, String> {
        self.json["street_forms"].as_object().map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect()).unwrap_or_default()
    }

    /// Resolve a legacy label for the v1 export checks. Runtime selection uses the survey.
    pub fn form_for(&self, street_form: &str) -> Result<Option<Baked>> {
        let Some(species) = self.json["street_forms"][street_form].as_str() else {
            return Ok(None);
        };
        self.form(species).map(Some)
    }

    pub(crate) fn info(&self, species: &str) -> Result<ImpostorInfo> {
        let s = &self.json["species"][species];
        let num = |k: &str| s["info"][k].as_f64().map(|v| v as f32).ok_or_else(|| anyhow!("{species}: no info.{k}"));
        let c = s["info"]["center"].as_array().filter(|a| a.len() == 3).ok_or_else(|| anyhow!("{species}: no info.center"))?;
        let center = [0, 1, 2].map(|k| c[k].as_f64().unwrap_or(0.0) as f32);
        let info = ImpostorInfo { center, radius: num("radius")?, fade: [0.0; 4], top: num("top")?, reach: num("reach")?, transmission: num("transmission")?, flags: 0 };
        if [info.top, info.reach, info.radius].iter().any(|&v| !v.is_finite() || v <= 0.0) {
            bail!("photoreal {species}: invalid impostor dimensions");
        }
        Ok(info)
    }

    pub(crate) fn form(&self, species: &str) -> Result<Baked> {
        let info = self.info(species)?;
        let s = &self.json["species"][species];
        let albedo = self.png(&s["albedo"])?;
        let aux = self.png(&s["aux"])?;
        crate::impostor_bake::form_from_first(info, &albedo, &aux).with_context(|| format!("photoreal {species}"))
    }

    /// A cache hit skips PNG decoding, but must still reject a missing or modified source.
    pub(crate) fn verify_surveyed(&self) -> Result<()> {
        for (_, species) in SURVEYED {
            for layer in ["albedo", "aux"] {
                checked_bytes(&self.dir, &self.json["species"][species][layer])?;
            }
        }
        Ok(())
    }

    /// A stored level's RGBA, its digest checked against the provenance.
    fn png(&self, entry: &serde_json::Value) -> Result<Vec<u8>> {
        Ok(crate::props_lib::decode_png(&checked_bytes(&self.dir, entry)?)?.2)
    }
}

/// The add-on's leaf alpha cut (its materials.py: `alpha > 0.45`), the bake's alpha test.
pub const LEAF_CUT: f32 = 0.45;

/// The species the add-on grows, in its order.
pub const SPECIES: [&str; 3] = ["heartleaf", "cypress", "gum"];

/// v1.0.1 species.py names Monterey cypress and lemon-scented gum. Their survey keys
/// come from sf-tree-species-v1.json. Heartleaf has no unambiguous species identity.
pub(crate) const SURVEYED: [(&str, &str); 2] = [("Cupressus macrocarpa", "cypress"), ("Corymbia citriodora", "gum")];

/// The historical v1 exporter groupings by habit. These do not identify a surveyed tree.
pub const STREET_FORMS: [(&str, &str); 4] = [("street-round", "heartleaf"), ("street-dome", "heartleaf"), ("street-high", "cypress"), ("street-mature", "gum")];

/// One exported tree (`photoreal-export.py`'s `.eotree`) as the bake's mesh.
pub fn read_tree(path: &Path) -> Result<eo_props::eztree::EzMesh> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    decode_tree(path, &b)
}

fn decode_tree(path: &Path, b: &[u8]) -> Result<eo_props::eztree::EzMesh> {
    if b.len() < 16 || &b[..8] != b"EOPTREE1" {
        bail!("{}: not an EOPTREE1 file", path.display());
    }
    let nv = u32::from_le_bytes(b[8..12].try_into()?) as usize;
    let nt = u32::from_le_bytes(b[12..16].try_into()?) as usize;
    const REC: usize = 4 * 11 + 1;
    let (verts, idx) = (16..16 + nv * REC, 16 + nv * REC..16 + nv * REC + nt * 12);
    if b.len() != idx.end {
        bail!("{}: {} bytes, {} wanted", path.display(), b.len(), idx.end);
    }
    let f = |r: &[u8], k: usize| f32::from_le_bytes(r[4 * k..4 * k + 4].try_into().unwrap());
    let mut m = eo_props::eztree::EzMesh::default();
    for r in b[verts].chunks_exact(REC) {
        m.positions.push([f(r, 0), f(r, 1), f(r, 2)]);
        m.normals.push([f(r, 3), f(r, 4), f(r, 5)]);
        m.uvs.push([f(r, 6), f(r, 7)]);
        m.colors.push([f(r, 8), f(r, 9), f(r, 10)]);
        m.part.push(r[44]);
    }
    m.indices = b[idx].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    Ok(m)
}

/// Bake each species exported in `meshes` (its `.eotree` and `_leaf.png` / `_bark.png`) into
/// `out`: its first albedo and aux levels as PNGs and the provenance naming them, with the
/// sources' digests. `addon` is the add-on archive the meshes were grown from.
pub fn bake_stored(meshes: &Path, addon: &Path, out: &Path) -> Result<()> {
    let alpha_test = LEAF_CUT;
    use crate::impostor_bake::{AUX_SIDE, Image, Leaves, SIDE, Source, bake_form_rgba};
    std::fs::create_dir_all(out)?;
    let mut species = serde_json::Map::new();
    for key in SPECIES {
        let tree = meshes.join(format!("{key}.eotree"));
        let mesh = read_tree(&tree)?;
        let img = |stem: &str| -> Result<Image> {
            let p = meshes.join(format!("{key}_{stem}.png"));
            let (w, h, rgba) = crate::props_lib::decode_png(&std::fs::read(&p).with_context(|| p.display().to_string())?)?;
            Ok(Image::new(w, h, &rgba))
        };
        let (leaf, bark) = (img("leaf")?, img("bark")?);
        let t0 = std::time::Instant::now();
        let (info, al, ax) = bake_form_rgba(&Source { mesh: &mesh, leaves: Leaves::Own { leaf: &leaf, bark: &bark }, transmission: 1.0, flags: 0 }, &leaf, alpha_test);
        let albedo = write_png(out, &format!("photoreal-{key}-albedo-v1.png"), SIDE, &al[0])?;
        let aux = write_png(out, &format!("photoreal-{key}-aux-v1.png"), AUX_SIDE, &ax[0])?;
        eprintln!("photoreal {key}: {} triangles baked in {:.1} s, top {:.2} m, reach {:.2} m", mesh.indices.len() / 3, t0.elapsed().as_secs_f64(), info.top, info.reach);
        species.insert(
            key.into(),
            serde_json::json!({
                "albedo": albedo, "aux": aux,
                "info": { "center": info.center, "radius": info.radius, "top": info.top, "reach": info.reach, "transmission": info.transmission },
                "mesh": { "file": format!("{key}.eotree"), "sha256": sha256_file(&tree)?, "triangles": mesh.indices.len() / 3 },
            }),
        );
    }
    let doc = serde_json::json!({
        "about": "The Photoreal Trees add-on's species as far-tree impostors (eo-render photoreal_trees.rs, --photoreal-impostors). Each species is grown in headless Blender by scripts/vegetation/photoreal-export.py (seed 7) and baked by eo-render's impostor bake (examples/photoreal_impostors.rs); the PNGs are the bake's first albedo and aux levels, the game builds the rest.",
        "source": {
            "addon": addon.file_name().map(|s| s.to_string_lossy().to_string()),
            "addon_sha256": sha256_file(addon)?,
            "author": "the repository owner",
            "licence": "Apache-2.0",
            "licence_note": "The add-on ships as GPL-3.0-or-later; its author, the repository owner, licenses its textures and the trees grown from it to this repository under its Apache-2.0 licence (owner, 2026-12-11).",
        },
        "bake": { "grid": crate::impostor_bake::GRID, "frame": crate::impostor_bake::FRAME, "aux_frame": crate::impostor_bake::AUX_FRAME, "alpha_test": alpha_test, "version": crate::impostor_bake::BAKE_VERSION },
        "street_forms": STREET_FORMS.iter().map(|(f, s)| (f.to_string(), serde_json::Value::from(*s))).collect::<serde_json::Map<_, _>>(),
        "species": species,
    });
    std::fs::write(out.join(PROVENANCE), serde_json::to_string_pretty(&doc)? + "\n")?;
    Ok(())
}

fn sha256_file(p: &Path) -> Result<String> {
    use sha2::Digest;
    let bytes = std::fs::read(p).with_context(|| p.display().to_string())?;
    Ok(sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect())
}

fn write_png(dir: &Path, name: &str, side: u32, rgba: &[u8]) -> Result<serde_json::Value> {
    let path = dir.join(name);
    {
        let f = std::fs::File::create(&path).with_context(|| path.display().to_string())?;
        let mut e = png::Encoder::new(std::io::BufWriter::new(f), side, side);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()?.write_image_data(rgba)?;
    }
    Ok(serde_json::json!({ "file": name, "sha256": sha256_file(&path)? }))
}

fn checked_bytes(dir: &Path, entry: &serde_json::Value) -> Result<Vec<u8>> {
    use sha2::Digest;
    let file = entry["file"].as_str().ok_or_else(|| anyhow!("an entry with no file"))?;
    let want = entry["sha256"].as_str().ok_or_else(|| anyhow!("{file}: no sha256"))?;
    let path = dir.join(file);
    let bytes = std::fs::read(&path).with_context(|| path.display().to_string())?;
    let got: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if got != want {
        bail!("{}: sha256 {got} is not its provenance's {want}", path.display());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photoreal_cache_validation_checks_only_the_surveyed_presets() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut pr = Photoreal::read(&repo).unwrap();
        pr.json["species"]["heartleaf"] = serde_json::Value::Null;
        pr.verify_surveyed().unwrap();
        for (_, species) in SURVEYED {
            let info = pr.info(species).unwrap();
            assert_eq!(info, pr.form(species).unwrap().info);
            let digest = std::mem::replace(&mut pr.json["species"][species]["aux"]["sha256"], "mismatch".into());
            assert!(pr.verify_surveyed().is_err());
            pr.json["species"][species]["aux"]["sha256"] = digest;
            pr.json["species"][species]["info"]["reach"] = 0.into();
            assert!(pr.info(species).is_err());
        }
    }

    #[test]
    fn every_mapped_street_form_is_a_street_species() {
        let ids = eo_props::eztree::street_tree_species().unwrap();
        for (form, species) in STREET_FORMS {
            assert!(ids.iter().any(|s| s == form), "{form} is not a street species: {ids:?}");
            assert!(SPECIES.contains(&species), "{form} maps to {species}");
        }
    }

    #[test]
    fn the_stored_set_loads_checked_at_the_bakes_sizes() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let pr = Photoreal::read(&repo).unwrap();
        let mapped = pr.street_forms();
        assert_eq!(mapped.len(), STREET_FORMS.len(), "the provenance maps what the code does");
        for (form, species) in STREET_FORMS {
            assert_eq!(mapped.get(form).map(String::as_str), Some(species));
            let b = pr.form_for(form).unwrap().expect("a mapped form");
            let side = |s: u32, l: usize| eo_assets::bc::bc7_bytes(s >> l, s >> l);
            assert_eq!(b.albedo.iter().map(Vec::len).collect::<Vec<_>>(), (0..crate::impostor_bake::LEVELS as usize).map(|l| side(crate::impostor_bake::SIDE, l)).collect::<Vec<_>>());
            assert_eq!(b.aux.iter().map(Vec::len).collect::<Vec<_>>(), (0..crate::impostor_bake::AUX_LEVELS as usize).map(|l| side(crate::impostor_bake::AUX_SIDE, l)).collect::<Vec<_>>());
            assert!(b.info.top > 5.0 && b.info.reach > 2.0 && b.info.radius > b.info.reach, "{form}: {:?}", b.info);
        }
        assert!(pr.form_for("street-pollard-bare").unwrap().is_none(), "an unmapped form keeps its own");
    }
}
