//! (`--arbor`, eo-app; off by default) The arbor street trees
//! (`eo_props::arbor`): one render model per hero species' variant,
//! `ARBOR_BASE + slot`, past the library's other models (the models array grows
//! by them only with the switch; their bounding spheres carry the weather
//! wind's sway, `WIND_PAD_M`, as the street trees' range does in the cull),
//! each with its near, mid and far forms (a far form shared by its group of
//! variants is one mesh); the bark on the vegetation atlas's bark cell (the
//! street trees' own bark material), the leaves on the species' leaf-cluster
//! cards, one kit layer a species (albedo with alpha, the card-frame normal map,
//! the orm map: R the lower face's share, G roughness, B metalness 0, A
//! thickness), read from `public/assets/vegetation/arbor/` and checked against
//! the digests its provenance records (a changed file is refused: no arbor tree
//! is drawn). The leaves' material takes the maps the regular props shader
//! reads (`P_GLB_MAPS`: normal map, roughness); under `--leaf-pbr` it also
//! carries the leaf optics the leaf pipeline reads (props_leaf_pbr.wgsl):
//! `emissive` the lower face's albedo over the upper's and the lower face's
//! roughness, `rough_flatten` the leaf's transmission, `thin_absorption` its
//! thickness (mm). The arbor meshes are the library's last, so the cull can
//! send their alpha-tested parts to the leaf pipeline (`PropLibrary::arbor`).
//! Each form goes in through `arbor_mesh`: its vertices as `tree_mesh_bark`
//! writes an ez form's, plus its leaves' card ids (the colour's alpha) and
//! crown-bake visibility (the normal's w), each card on the leaf material of
//! its layer slot.

use super::*;
use eo_props::arbor::{ArborLibrary, Cards, Level, TAXA, VARIANTS, slot};

/// The first arbor model: past every other render model.
pub const ARBOR_BASE: u32 = RENDER_MODEL_COUNT as u32;
pub const ARBOR_MODELS: u32 = (TAXA.len() * VARIANTS) as u32;
/// The bounding pad (m) for the weather wind's sway (props_cull.wgsl `pr_sphere` pads the street
/// trees' range by the live wind; the arbor models are past it).
pub(crate) const WIND_PAD_M: f32 = 1.0;

/// What the arbor cook added to the library.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ArborCooked {
    /// The first arbor mesh (all meshes from it are arbor meshes).
    pub first_mesh: u32,
    /// The species' kit layers, in species order.
    pub layers: Vec<u32>,
}

/// One card atlas, read and checked against its provenance digest.
fn atlas(repo: &std::path::Path, cards: &Cards, kind: &str) -> anyhow::Result<(usize, usize, Vec<u8>)> {
    use sha2::Digest;
    let f = cards.files.get(kind).ok_or_else(|| anyhow::anyhow!("no {kind} file in the cards' provenance"))?;
    let path = repo.join("public/assets/vegetation/arbor").join(&f.file);
    let bytes = std::fs::read(&path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
    let got: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if got != f.sha256 {
        anyhow::bail!("{}: sha256 {got} is not its provenance's {} (bake the cards again with scripts/vegetation/bake-twig-cards.py)", path.display(), f.sha256);
    }
    let (w, h, rgba) = decode_png(&bytes)?;
    if w as u32 != f.width || h as u32 != f.height {
        anyhow::bail!("{}: {w} x {h}, its provenance says {} x {}", path.display(), f.width, f.height);
    }
    Ok((w, h, rgba))
}

/// A `tile` x `tile` block of an RGBA atlas `w` wide, at (x0, y0).
fn crop(rgba: &[u8], w: usize, x0: u32, y0: u32, tile: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((tile * tile * 4) as usize);
    for y in 0..tile as usize {
        let row = (y0 as usize + y) * w + x0 as usize;
        out.extend_from_slice(&rgba[row * 4..(row + tile as usize) * 4]);
    }
    out
}

/// Add the arbor models (with `x.arbor`); None (and nothing added) when the cards cannot be read.
pub(crate) fn cook(out: &mut Out, repo: &std::path::Path, x: &LibExtras, m_bark: u32) -> Option<ArborCooked> {
    let lib: &ArborLibrary = x.arbor?;
    let cards = match Cards::get() {
        Ok(c) => c,
        Err(e) => {
            out.missing.push(format!("arbor cards: {e:#}; no arbor tree drawn"));
            return None;
        }
    };
    let maps = (atlas(repo, cards, "albedo"), atlas(repo, cards, "normal"), atlas(repo, cards, "orm"));
    let (alb, nor, orm) = match maps {
        (Ok(a), Ok(n), Ok(o)) => (a, n, o),
        (a, n, o) => {
            let e = a.err().or(n.err()).or(o.err()).map(|e| format!("{e:#}")).unwrap_or_default();
            out.missing.push(format!("arbor cards: {e}; no arbor tree drawn"));
            return None;
        }
    };
    if cards.tile != crate::props_lib::ALBEDO_RES || cards.aux_tile != crate::props_lib::AUX_RES {
        out.missing.push(format!("arbor cards: tiles {} / {} px, the props arrays take {} / {}; no arbor tree drawn", cards.tile, cards.aux_tile, crate::props_lib::ALBEDO_RES, crate::props_lib::AUX_RES));
        return None;
    }
    // one kit layer and one leaf material a species
    let mut layers = vec![];
    let mut leaf = vec![];
    for t in TAXA {
        let (ax, ay) = cards.tile_origin(t, cards.tile);
        let (nx, ny) = cards.tile_origin(t, cards.aux_tile);
        out.layers.push([crop(&alb.2, alb.0, ax, ay, cards.tile), crop(&nor.2, nor.0, nx, ny, cards.aux_tile), crop(&orm.2, orm.0, nx, ny, cards.aux_tile)]);
        let layer = out.layers.len() as u32 - 1;
        layers.push(layer);
        let o = cards.of(t);
        let m = push_mat(out.materials, [255; 3], o.roughness[0] as f32, 0.0, P_TEX | P_CUT | P_LEAF | P_GLB_MAPS, layer as i32);
        if x.leaf_pbr {
            // (`--leaf-pbr`) the leaf optics the leaf pipeline reads (props_leaf_pbr.wgsl)
            let ratio = |k: usize| (o.lower[k] / o.upper[k].max(1e-4)) as f32;
            let mat = &mut out.materials[m as usize];
            mat.emissive = [ratio(0), ratio(1), ratio(2), o.roughness[1] as f32];
            mat.rough_flatten = o.transmission as f32;
            mat.thin_absorption = o.thickness_mm as f32;
        }
        leaf.push(m);
    }
    out.sources.push(format!("arbor leaf cards: {} ({} species, kit layers {}..={})", cards.version, TAXA.len(), layers[0], layers[layers.len() - 1]));
    let first_mesh = out.meshes.len() as u32;
    let far = if x.tree_crowns { crate::hlod_trees::CROWN_FAR_M } else { 360.0 };
    let end = (ARBOR_BASE + ARBOR_MODELS) as usize;
    if out.models.len() < end {
        out.models.resize(end, GpuPropModel { meshes: [NONE; 4], ..Default::default() });
    }
    // a shared far form is one mesh
    let mut shared: Vec<(*const eo_props::arbor::ArborForm, u32)> = vec![];
    for t in TAXA {
        let fits = super::tree_volume::enabled().then(|| {
            let layer = &out.layers[layers[t as usize] as usize][0];
            super::tree_volume::Fit::arbor(layer, cards.tile as usize)
        });
        for v in 0..VARIANTS {
            let mut ids = [NONE; 3];
            for (k, level) in [Level::Near, Level::Mid, Level::Far].into_iter().enumerate() {
                let f = lib.form(t, v, level);
                let key = std::sync::Arc::as_ptr(f);
                if let Some(&(_, id)) = shared.iter().find(|(p, _)| *p == key) {
                    ids[k] = id;
                    continue;
                }
                // (the form's card layers onto the species' leaf materials: one layer a species)
                let start = out.b.v.len() + f.mesh.user.wood_vertex_count as usize;
                arbor_mesh(&mut out.b, f, m_bark, &leaf[t as usize..=t as usize], f32::INFINITY);
                if let Some(fits) = &fits {
                    let leaves = &mut out.b.v[start..];
                    super::tree_volume::arbor(leaves, fits, leaves.len() == f.cards * 6);
                }
                ids[k] = out.finish();
                if level == Level::Far {
                    shared.push((key, ids[k]));
                }
            }
            out.set(ARBOR_BASE + slot(t, v) as u32, ids, [TREE_NEAR_M, TREE_MID_END_M, 0.0, far], 3, 0.15 + WIND_PAD_M);
            if x.tree_impostors {
                out.camera_end(ARBOR_BASE + slot(t, v) as u32);
            }
        }
    }
    out.sources.push(format!("arbor street trees: {} models, {} meshes (arbor cook {})", ARBOR_MODELS, out.meshes.len() as u32 - first_mesh, if lib.from_cache { "from cache" } else { "baked" }));
    Some(ArborCooked { first_mesh, layers })
}
