//! (`--grown-trees`, eo-app; off by default) V3's first tree in the game: a pollarded London
//! plane's hero level (eo-props `arbor::hero3`: its welded old wood, this year's shoots and every
//! leaf grown on a bud of a shoot) drawn as the close mesh of each pollarded plane slot
//! (`ARBOR_BASE + slot`, `meshes[3]`, to `HERO_RANGE_M`: the props cull's close level, drawn for
//! the camera and the near sun cascade below `lod[2]`, cross-faded into the grown tree's near form
//! past it). Each leaf is its own small mesh (`hero3::draw`): the leaf map's painted stalk drawn
//! from the leaf's foot on its shoot's bark, so the leaf is attached by construction.
//!
//! The leaves: the plane's leaf maps (`public/assets/vegetation/arbor/leaves/`, CC0, made by
//! `scripts/vegetation/leaf-gen.py` and packed by `leaf-atlas.py`, each file checked against the
//! digest its provenance records: a changed file is refused and no hero level is drawn), one kit
//! layer a map (its albedo tile at the props' albedo size; its normal map and roughness at the
//! auxiliary size: the orm's R 0, every texel the upper face as the map was made, G the upper
//! face's roughness, A the blade's thickness), one leaf material a map with the plane card's
//! optics (`arbor::Cards`: its roughness, lower-over-upper colour, transmission and thickness, the
//! same species' cited values the grown trees' cards carry), so the leaves draw in the leaf
//! pipeline like the cards. The wood: the grown trees' bark texture (the vegetation atlas's bark
//! cell, `bark_cell`) projected on each triangle's facing plane (`bark_uvs`: the welded surface
//! has no bark UVs of its own), times the plane's bark tint and mottle (`trunk_params.rs`) in the
//! vertex colour, as the grown trees' bark takes them.
//!
//! Each hero level is drawn at the size of the near form its slot's instances are scaled from (the
//! grown near form's height over the hero's), so a placed plane's scale applies to both alike.

use super::*;
use eo_props::arbor::hero3::{HeroForm, LeafMap, draw, leaf_maps, tile_coverage};
use eo_props::arbor::{ArborLibrary, Cards, Level, Taxon, slot};

/// Where the hero level ends (m, the props' level distance): the hero port plan's close level
/// (tree-look-1201 `hero/GAME-PORT-PLAN.md`: L0 to 20 m, the owner's choice of 2026-12-02).
pub const HERO_RANGE_M: f32 = 20.0;
/// The plane's blade thickness as the orm's alpha holds it (1 = 0.6 mm, props_leaf_pbr.wgsl).
const ORM_THICK_FULL_MM: f64 = 0.6;

/// One leaf-map file, read and checked against the digest its provenance records.
fn leaf_file(repo: &std::path::Path, prov: &serde_json::Value, name: &str) -> anyhow::Result<(usize, usize, Vec<u8>)> {
    use sha2::Digest;
    let rel = format!("public/assets/vegetation/arbor/leaves/london-plane-leaves-{name}.png");
    let want = prov["files"]
        .as_array()
        .and_then(|fs| fs.iter().find(|f| f["path"].as_str() == Some(rel.as_str())))
        .and_then(|f| f["sha256"].as_str())
        .ok_or_else(|| anyhow::anyhow!("{rel}: not in the leaf maps' provenance"))?;
    let bytes = std::fs::read(repo.join(&rel)).map_err(|e| anyhow::anyhow!("{rel}: {e}"))?;
    let got: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if got != want {
        anyhow::bail!("{rel}: sha256 {got} is not its provenance's {want}");
    }
    decode_png(&bytes)
}

/// Tile `t` (`px` square) of an RGBA atlas `w` wide, averaged down by `step` texels a side.
fn tile_down(rgba: &[u8], w: usize, t: [u32; 2], px: usize, step: usize) -> Vec<[u8; 4]> {
    let n = px / step;
    let mut out = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            let mut s = [0u32; 4];
            for dy in 0..step {
                for dx in 0..step {
                    let (ax, ay) = (t[0] as usize * px + x * step + dx, t[1] as usize * px + y * step + dy);
                    let p = &rgba[(ay * w + ax) * 4..][..4];
                    for k in 0..4 {
                        s[k] += p[k] as u32;
                    }
                }
            }
            let d = (step * step) as u32;
            out.push(s.map(|v| ((v + d / 2) / d) as u8));
        }
    }
    out
}

/// The mean linear colour of tile `t` (`px` square) of an RGBA atlas `w` wide over the texels a
/// leaf covers (alpha at least half, the alpha test's).
fn tile_mean_linear(rgba: &[u8], w: usize, t: [u32; 2], px: usize) -> [f64; 3] {
    let (mut s, mut n) = ([0f64; 3], 0f64);
    for y in t[1] as usize * px..(t[1] as usize + 1) * px {
        for x in t[0] as usize * px..(t[0] as usize + 1) * px {
            let p = &rgba[(y * w + x) * 4..][..4];
            if p[3] >= 128 {
                for k in 0..3 {
                    s[k] += lin(p[k]) as f64;
                }
                n += 1.0;
            }
        }
    }
    s.map(|v| v / n.max(1.0))
}

/// The bark's period on the hero's wood (m): the grown trees' bark period (eo-props `arbor/mesh.rs`
/// `BARK_PERIOD_M`, the vegetation atlas's bark cell 1.2 m up a branch), here both ways.
pub const HERO_BARK_PERIOD_M: f32 = 1.2;

/// The vegetation atlas's bark cell (the grown trees' bark texture: ambientCG Bark001, CC0, as the
/// atlas's provenance records): its mean linear colour, and an albedo layer at the props' albedo
/// size holding the cell two by two (each copy at half the size), so a wood triangle's texture
/// coordinates, moved by whole periods into the first copy, stay inside the layer (the props'
/// texture coordinates are clamped to 0..1) while the sampler runs on across the copies' seams.
/// None when the atlas does not load.
pub(crate) fn bark_cell(repo: &std::path::Path, js: &JsProps) -> Option<([f32; 3], Vec<u8>)> {
    let atlas = &js.consts["vegetationAtlas"];
    let path = repo.join("public").join(atlas["url"].as_str().unwrap_or("assets/vegetation/ez-vegetation-atlas-v1.png"));
    let (w, h, rgba) = std::fs::read(&path).map_err(anyhow::Error::from).and_then(|b| decode_png(&b)).ok()?;
    let c = &eo_props::eztree::EzData::get().ok()?.bark;
    // UVs y-up; the PNG rows top first
    let (x0, x1) = ((c.u0 * w as f64) as usize, ((c.u1 * w as f64) as usize).min(w));
    let (y0, y1) = (((1.0 - c.v1) * h as f64) as usize, (((1.0 - c.v0) * h as f64) as usize).min(h));
    let (cw, ch) = (x1.checked_sub(x0)?, y1.checked_sub(y0)?);
    if cw == 0 || ch == 0 {
        return None;
    }
    let (mut s, mut n) = ([0f64; 3], 0f64);
    let mut cell = Vec::with_capacity(cw * ch * 4);
    for y in y0..y1 {
        for x in x0..x1 {
            let p = &rgba[(y * w + x) * 4..][..4];
            for k in 0..3 {
                s[k] += lin(p[k]) as f64;
            }
            n += 1.0;
            cell.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
    }
    let half = crate::props_lib::ALBEDO_RES as usize / 2;
    let small = crate::props_lib::resample(cw, ch, &cell, 4, half as u32);
    let full = 2 * half;
    let mut layer = vec![0u8; full * full * 4];
    for y in 0..full {
        for x in 0..full {
            let (o, i) = ((y * full + x) * 4, ((y % half) * half + x % half) * 4);
            layer[o..o + 4].copy_from_slice(&small[i..i + 4]);
        }
    }
    Some(([(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32], layer))
}

/// A wood triangle's texture coordinates in the bark layer (`bark_cell`): projected on the plane
/// its face turns to most (x: z and y; y: x and z; z: x and y, so up a trunk the cell runs up as
/// it does along a grown tree's branch), in periods of `HERO_BARK_PERIOD_M`, moved by whole periods
/// into the layer's first copy; with the axis and the move, the key its vertices share.
fn bark_uvs(p: [[f32; 3]; 3]) -> ([[f32; 2]; 3], (u8, i32, i32)) {
    let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let axis = if n[0].abs() >= n[1].abs() && n[0].abs() >= n[2].abs() {
        0u8
    } else if n[1].abs() >= n[2].abs() {
        1
    } else {
        2
    };
    let proj = |q: [f32; 3]| -> [f32; 2] {
        let (a, b) = match axis {
            0 => (q[2], q[1]),
            1 => (q[0], q[2]),
            _ => (q[0], q[1]),
        };
        [a / HERO_BARK_PERIOD_M, b / HERO_BARK_PERIOD_M]
    };
    let t = p.map(proj);
    let (fu, fv) = (t.iter().map(|q| q[0]).fold(f32::MAX, f32::min).floor(), t.iter().map(|q| q[1]).fold(f32::MAX, f32::min).floor());
    (t.map(|q| [0.5 * (q[0] - fu), 0.5 * (q[1] - fv)]), (axis, fu as i32, fv as i32))
}

/// Add the hero levels: each pollarded plane slot's close mesh. Nothing added (and a note in
/// `missing`) when the leaf maps cannot be read.
pub(crate) fn cook(out: &mut Out, repo: &std::path::Path, lib: &ArborLibrary, heroes: &[HeroForm], bark: ([f32; 3], Vec<u8>), leaf_pbr: bool) {
    let prov: serde_json::Value = match serde_json::from_str(eo_props::arbor::hero3::LEAVES_PROVENANCE) {
        Ok(v) => v,
        Err(e) => {
            out.missing.push(format!("grown trees: the leaf maps' provenance: {e}; no hero level drawn"));
            return;
        }
    };
    let files = (leaf_file(repo, &prov, "albedo"), leaf_file(repo, &prov, "normal"), leaf_file(repo, &prov, "rough"));
    let (alb, nor, rgh) = match files {
        (Ok(a), Ok(n), Ok(r)) => (a, n, r),
        (a, n, r) => {
            let e = a.err().or(n.err()).or(r.err()).map(|e| format!("{e:#}")).unwrap_or_default();
            out.missing.push(format!("grown trees: {e}; no hero level drawn"));
            return;
        }
    };
    let tile = prov["layout"]["tile"].as_u64().unwrap_or(0) as usize;
    let aux_step = tile / crate::props_lib::AUX_RES as usize;
    if tile != crate::props_lib::ALBEDO_RES as usize || aux_step == 0 || tile % crate::props_lib::AUX_RES as usize != 0 || [alb.0, nor.0, rgh.0].iter().any(|&w| w != 2 * tile) {
        out.missing.push(format!("grown trees: leaf tiles of {tile} px in {} px maps, the props arrays take {} / {}; no hero level drawn", alb.0, crate::props_lib::ALBEDO_RES, crate::props_lib::AUX_RES));
        return;
    }
    let probe = match leaf_maps([0.5; 4]) {
        Ok(m) => m,
        Err(e) => {
            out.missing.push(format!("grown trees: {e:#}; no hero level drawn"));
            return;
        }
    };
    let cover: [f64; 4] = std::array::from_fn(|k| tile_coverage(&alb.2, alb.0, probe[k].tile, tile));
    let maps: [LeafMap; 4] = match leaf_maps(cover) {
        Ok(m) => m,
        Err(e) => {
            out.missing.push(format!("grown trees: {e:#}; no hero level drawn"));
            return;
        }
    };
    // the plane card's optics (the cited values the grown trees' leaves carry)
    let o = match Cards::get() {
        Ok(c) => c.of(Taxon::LondonPlane),
        Err(e) => {
            out.missing.push(format!("grown trees: the plane card's optics: {e:#}; no hero level drawn"));
            return;
        }
    };
    // the leaves' hue: the leaf maps' mean upper face (over the drawn leaves, by map) brought to
    // the plane card's measured upper face (its red and blue over its green: `arbor::Cards`, the
    // cards' colour reference, ColorChecker foliage and LOPEX93), so the hero's leaves and the
    // near form's cards past 20 m are one species' colour; the green, the leaves' level, kept
    let means: [[f64; 3]; 4] = std::array::from_fn(|k| tile_mean_linear(&alb.2, alb.0, maps[k].tile, tile));
    let mut drawn_by_map = [0f64; 4];
    for l in heroes.iter().flat_map(|f| &f.leaves) {
        drawn_by_map[l.map as usize % 4] += 1.0;
    }
    let n_drawn = drawn_by_map.iter().sum::<f64>().max(1.0);
    let mean: [f64; 3] = std::array::from_fn(|c| (0..4).map(|k| drawn_by_map[k] * means[k][c]).sum::<f64>() / n_drawn);
    let to_card = |c: usize| ((o.upper[c] / o.upper[1].max(1e-6)) / (mean[c] / mean[1].max(1e-6))) as f32;
    let leaf_hue = [to_card(0), 1.0, to_card(2)];
    let thick = o.thickness_mm;
    let a_thick = ((thick / ORM_THICK_FULL_MM).clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut leaf = [0u32; 4];
    for (k, m) in maps.iter().enumerate() {
        let (ax, ay) = (m.tile[0] as usize * tile, m.tile[1] as usize * tile);
        let mut albedo = Vec::with_capacity(tile * tile * 4);
        for y in 0..tile {
            let row = (ay + y) * alb.0 + ax;
            albedo.extend_from_slice(&alb.2[row * 4..(row + tile) * 4]);
        }
        let normal: Vec<u8> = tile_down(&nor.2, nor.0, m.tile, tile, aux_step).into_iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        let orm: Vec<u8> = tile_down(&rgh.2, rgh.0, m.tile, tile, aux_step).into_iter().flat_map(|p| [0, p[0], 0, a_thick]).collect();
        out.layers.push([albedo, normal, orm]);
        let layer = out.layers.len() as u32 - 1;
        let mat = push_mat(out.materials, [255; 3], o.roughness[0] as f32, 0.0, P_TEX | P_CUT | P_LEAF | P_GLB_MAPS, layer as i32);
        if leaf_pbr {
            let ratio = |c: usize| (o.lower[c] / o.upper[c].max(1e-4)) as f32;
            let mt = &mut out.materials[mat as usize];
            mt.emissive = [ratio(0), ratio(1), ratio(2), o.roughness[1] as f32];
            mt.rough_flatten = o.transmission as f32;
            mt.thin_absorption = o.thickness_mm as f32;
        }
        leaf[k] = mat;
    }
    // the wood: the grown trees' bark texture (the atlas's bark cell, `bark_cell`) times the
    // plane's bark tint and mottle in the vertex colour, as the grown trees' bark (`arbor_mesh`:
    // the atlas bark on a white material, the tint in the vertex colour)
    out.layers.push([bark.1, crate::props_lib::flat_layer([128, 128, 255, 255], crate::props_lib::AUX_RES), crate::props_lib::flat_layer([255, 255, 0, 255], crate::props_lib::AUX_RES)]);
    let bark_layer = out.layers.len() as i32 - 1;
    let m_wood = push_mat(out.materials, [255; 3], 0.9, 0.0, P_TEX, bark_layer);
    let mut drawn = vec![];
    for f in heroes {
        let near = lib.form(Taxon::LondonPlane, f.variant, Level::Near);
        if !(near.height_m > 0.0 && f.height > 0.0) {
            continue;
        }
        let k = near.height_m / f.height;
        let d = draw(f, &maps, k);
        let m = &d.mesh;
        let height = m.positions.iter().map(|p| p[1]).fold(1.0f32, f32::max);
        // the wind's weight up the tree, as the grown trees' (`arbor_mesh`)
        let wind = |p: [f32; 3], is_leaf: bool| {
            let y = (p[1] / height).clamp(0.0, 1.0);
            if is_leaf { 0.15 + 0.85 * y.powf(1.5) } else { 0.6 * y * y }
        };
        // the leaves' vertices as drawn; the wood's made per triangle (`bark_uvs`), shared by the
        // triangles of one projection and one period
        let mut ids = vec![u32::MAX; m.positions.len()];
        for i in (0..m.positions.len()).filter(|&i| m.part[i] != 0) {
            let (c, uv) = (m.colors[i], m.uvs[i]);
            let c: [f32; 3] = std::array::from_fn(|k| (c[k] * leaf_hue[k]).min(1.0));
            let id = out.b.vert_rgba(m.positions[i], m.normals[i], 0, [uv[0], 1.0 - uv[1]], [to_srgb8(c[0]), to_srgb8(c[1]), to_srgb8(c[2]), d.leaf_id[i]], leaf[d.map[i] as usize % 4]);
            out.b.v[id as usize].pad = wind(m.positions[i], true).to_bits();
            ids[i] = id;
        }
        let mut wood: std::collections::HashMap<(u32, u8, i32, i32), u32> = std::collections::HashMap::new();
        for t in m.indices.chunks_exact(3) {
            let is_leaf = m.part[t[0] as usize] != 0;
            if is_leaf {
                out.b.tri(true, ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize]);
                continue;
            }
            let (uvs, key) = bark_uvs([0, 1, 2].map(|j| m.positions[t[j] as usize]));
            let v: [u32; 3] = std::array::from_fn(|j| {
                let i = t[j];
                *wood.entry((i, key.0, key.1, key.2)).or_insert_with(|| {
                    let c = m.colors[i as usize];
                    let id = out.b.vert_rgba(m.positions[i as usize], m.normals[i as usize], 0, uvs[j], [to_srgb8(c[0]), to_srgb8(c[1]), to_srgb8(c[2]), d.leaf_id[i as usize]], m_wood);
                    out.b.v[id as usize].pad = wind(m.positions[i as usize], false).to_bits();
                    id
                })
            });
            out.b.tri(false, v[0], v[1], v[2]);
        }
        let hero = out.finish();
        let id = super::arbor_models::ARBOR_BASE + slot(Taxon::LondonPlane, f.variant) as u32;
        let model = out.models[id as usize];
        let ms = [model.meshes[0], model.meshes[1], model.meshes[2], hero];
        // the bounding sphere round all four levels, with the arbor trees' leaf and wind pad
        let (c, r) = out.sphere(&ms);
        let mm = &mut out.models[id as usize];
        mm.meshes[3] = hero;
        mm.lod[2] = HERO_RANGE_M;
        mm.center = c;
        mm.radius = r + 0.15 + super::arbor_models::WIND_PAD_M;
        drawn.push(format!("v{} {} leaves {} tris x{:.2}", f.variant, d.leaves, m.indices.len() / 3, k));
    }
    out.sources.push(format!("grown trees: {} pollarded plane hero levels to {HERO_RANGE_M} m ({}); leaf maps {} (cover {:.3} {:.3} {:.3} {:.3}); leaf hue x {:.3} {:.3} {:.3} to the card; bark the atlas cell (mean linear {:.3} {:.3} {:.3}) every {HERO_BARK_PERIOD_M} m", drawn.len(), drawn.join(", "), prov["version"].as_str().unwrap_or("?"), cover[0], cover[1], cover[2], cover[3], leaf_hue[0], leaf_hue[1], leaf_hue[2], bark.0[0], bark.0[1], bark.0[2]));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wood triangle's bark coordinates: inside the layer (the props clamp them to 0..1) for any
    /// triangle under a period across, anywhere on the tree; in periods of `HERO_BARK_PERIOD_M`
    /// (half the layer a period) on the plane its face turns to, up a trunk along the layer's v.
    #[test]
    fn bark_coordinates_stay_in_the_layer_at_the_period() {
        let p = HERO_BARK_PERIOD_M;
        for (k, base) in [[0.3f32, 0.2, -0.1], [-3.7, 11.9, 5.55], [1.19, 2.39, -0.01], [-0.6, 0.6, 0.6]].iter().enumerate() {
            // a trunk's side (facing x), a limb's top (facing y), a side facing z; each 0.9 periods across
            for (axis, tri) in [
                (0u8, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.9 * p], [0.0, 0.9 * p, 0.0]]),
                (1, [[0.0, 0.0, 0.0], [0.9 * p, 0.0, 0.0], [0.0, 0.0, 0.9 * p]]),
                (2, [[0.0, 0.0, 0.0], [0.9 * p, 0.0, 0.0], [0.0, 0.9 * p, 0.0]]),
            ] {
                let t = tri.map(|q: [f32; 3]| [q[0] + base[0], q[1] + base[1], q[2] + base[2]]);
                let (uv, key) = bark_uvs(t);
                assert_eq!(key.0, axis, "case {k}: the plane its face turns to");
                assert!(uv.iter().flatten().all(|x| (0.0..=1.0).contains(x)), "case {k} axis {axis}: {uv:?}");
                // its edges at half the layer a period
                let du = ((uv[1][0] - uv[0][0]).powi(2) + (uv[1][1] - uv[0][1]).powi(2)).sqrt();
                assert!((du - 0.45).abs() < 1e-4, "case {k} axis {axis}: an edge 0.9 periods long is {du} of the layer");
            }
        }
        // up a trunk (a face toward x or z) the height runs along v
        let (uv, _) = bark_uvs([[0.0, 1.0, 0.0], [0.0, 1.0, 0.1], [0.0, 1.5, 0.0]]);
        assert!((uv[2][1] - uv[0][1] - 0.5 * 0.5 / p).abs() < 1e-4 && (uv[2][0] - uv[0][0]).abs() < 1e-6);
    }
}
