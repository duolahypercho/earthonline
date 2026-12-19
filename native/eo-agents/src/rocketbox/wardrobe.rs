//! Native Rocketbox clothing on a single compact-renderer actor. No extra
//! draw, GPU binding, or change to the crowd's 1024 px texture arrays.
use super::{
    ATLAS_LEVELS, ATLAS_RES, Atlas, BODY_SLOT, Class, Glb, JOINTS, Manifest, ROUGH_CLOTH,
    bc_format, bc_level_bytes, compress_hd_chain, hd_region, read_verified, regions_of,
    root_from_env, srgb_lut,
};
use crate::{CLASS_PERSON, M_ATLAS, library::Library};
use anyhow::{Context, Result};

const SIDE: usize = ATLAS_RES as usize;
const NATIVE: u32 = 2 * ATLAS_RES;
const TILES: usize = 5;

// Four untouched quadrants. The fifth layer spans their joins. Three
// overlapping vertical strips and three horizontal ones share that layer.
// The middle 64 texels of each 128-wide strip keep a 32-texel apron on
// either side. The shader returns to the crowd atlas before mip 4.
// Keep the tangent XY channels in the original chart orientation.
fn source_texel(layer: usize, x: usize, y: usize) -> [usize; 2] {
    if layer < 4 {
        return [x + (layer % 2) * SIDE, y + (layer / 2) * SIDE];
    }
    let strip = y / 128;
    let across = SIDE - 64 + y % 128;
    let along = x + (strip % 3) * (SIDE / 2);
    match strip {
        0..=2 => [across, along],
        3..=5 => [along, across],
        _ => [0, 0], // unused bottom quarter
    }
}

fn tiles(glb: &Glb) -> Result<Option<[Atlas; TILES]>> {
    let regions = regions_of(glb)?;
    let Some(body) = hd_region(&regions, Class::Body) else {
        return Ok(None);
    };
    let (Some(color), Some(normal)) = (body.base_tex, body.normal_tex) else {
        return Ok(None);
    };
    if body.slot != BODY_SLOT || body.cutout {
        return Ok(None);
    }
    let mut layers = std::array::from_fn(|_| Atlas {
        res: ATLAS_RES,
        bc_levels: ATLAS_LEVELS,
        ..Default::default()
    });
    // One decoded source and one linear tile in memory at a time. The
    // hero cook filters albedo in linear light and normalizes mip normals.
    for (map, texture) in [color, normal].into_iter().enumerate() {
        let (w, h, rgba) = glb.texture_rgba(texture)?;
        if (w, h) != (NATIVE, NATIVE) {
            return Ok(None);
        }
        let lut = if map == 0 {
            srgb_lut()
        } else {
            std::array::from_fn(|i| i as f32 / 255.)
        };
        for (layer, atlas) in layers.iter_mut().enumerate() {
            let mut linear = Vec::with_capacity(SIDE * SIDE);
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let [u, v] = source_texel(layer, x, y);
                    let i = 4 * (v * w as usize + u);
                    linear.push([
                        lut[rgba[i] as usize],
                        lut[rgba[i + 1] as usize],
                        lut[rgba[i + 2] as usize],
                        1.,
                    ]);
                }
            }
            atlas.bc[map] =
                compress_hd_chain(linear, ATLAS_RES, bc_format(map), map == 0, false, map == 1);
        }
    }
    // Rocketbox has no authored ORM. Shading retains the shared atlas
    // roughness and AO. Fill the parallel BC1 array with one cloth block.
    let block = compress_hd_chain(
        vec![[1., ROUGH_CLOTH, 0., 1.]; 16],
        4,
        bc_format(2),
        false,
        false,
        false,
    );
    let bytes: usize = (0..ATLAS_LEVELS)
        .map(|mip| bc_level_bytes(2, ATLAS_RES >> mip))
        .sum();
    for layer in &mut layers {
        layer.bc[2] = block.repeat(bytes / block.len());
    }
    Ok(Some(layers))
}

fn player_material(lib: &Library) -> Option<usize> {
    let model = lib.models.get(lib.meta.player_model as usize)?;
    if model.class != CLASS_PERSON
        || model.joints as usize != JOINTS.len()
        || lib.generator.is_some()
    {
        return None;
    }
    let mesh = lib.meshes.get(model.meshes[0] as usize)?;
    let material = (lib.vertices.get(mesh.base_vertex as usize)?.tag & 0xffff) as usize;
    let mat = lib.materials.get(material)?;
    let atlas = lib.atlases.get(mat.layer as usize)?;
    (mat.flags & M_ATLAS != 0
        && mat.params[3] == 0.
        && lib.meta.atlas_res == ATLAS_RES
        && atlas.res == ATLAS_RES
        && atlas.bc_levels == ATLAS_LEVELS)
        .then_some(material)
}

/// Call after choosing a Rocketbox avatar, before uploading the agent library.
/// Its live palette and all LODs share the same material. Only the player shader
/// opts into the extra layers. A missing pack or an incompatible actor keeps the
/// original atlas. Never cache this per-session choice in the shared library.
pub fn install_player_wardrobe(lib: &mut Library) -> Result<bool> {
    let Some(material) = player_material(lib) else {
        return Ok(false);
    };
    let Some(id) = lib.meta.model_names.get(lib.meta.player_model as usize) else {
        return Ok(false);
    };
    let Some(root) = root_from_env() else {
        return Ok(false);
    };
    let manifest = Manifest::load()?;
    let Some(avatar) = manifest.avatars.iter().find(|a| a.pool && &a.id == id) else {
        return Ok(false);
    };
    let path = avatar
        .files
        .get("web")
        .context("missing Rocketbox wardrobe GLB")?;
    let bytes = read_verified(&root, &manifest, path)?;
    let glb = Glb::parse(&bytes)?;
    let Some(extra) = tiles(&glb)? else {
        return Ok(false);
    };
    // agents_draw.wgsl decodes this only on the player's M_ATLAS material.
    // Existing people use zero or a positive generated-head layer here.
    let first = lib.atlases.len();
    lib.atlases.extend(extra);
    lib.materials[material].params[3] = -(256. + first as f32);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentMaterial, AgentVertex, GpuMesh, GpuModel, rocketbox::bc_level_rgba};

    // The shader looks up texel centres with a 32-pixel transition each
    // side of a quadrant boundary. Test both joins including the crossing.
    fn address(u: usize, v: usize) -> (usize, usize, usize) {
        let vertical = (992..1056).contains(&u);
        if !vertical && !(992..1056).contains(&v) {
            return (u / SIDE + 2 * (v / SIDE), u % SIDE, v % SIDE);
        }
        let (along, across, row) = if vertical { (v, u, 0) } else { (u, v, 3) };
        let strip = (along.saturating_sub(256) / 512).min(2);
        (4, along - 512 * strip, across - 960 + 128 * (row + strip))
    }

    #[test]
    fn player_wardrobe_covers_native_chart_and_filters_across_joins() {
        for a in 0..2048 {
            for b in [
                0, 1, 767, 768, 991, 992, 1023, 1024, 1055, 1056, 1279, 1280, 2046, 2047,
            ] {
                for (u, v) in [(a, b), (b, a)] {
                    let (layer, x, y) = address(u, v);
                    assert_eq!(source_texel(layer, x, y), [u, v]);
                    // The bilinear footprint at mip 4 reaches eight source
                    // texels either way. Only actual chart edges may clamp.
                    for (dx, dy) in [
                        (8, 0),
                        (-8, 0),
                        (0, 8),
                        (0, -8),
                        (8, 8),
                        (8, -8),
                        (-8, 8),
                        (-8, -8),
                    ] {
                        let (nx, ny) = (u.wrapping_add_signed(dx), v.wrapping_add_signed(dy));
                        if nx < 2048 && ny < 2048 {
                            // The shader transposes UVs on the vertical seam.
                            // A horizontal source step moves down a row there.
                            let (di, dj) = if layer == 4 && (992..1056).contains(&u) {
                                (dy, dx)
                            } else {
                                (dx, dy)
                            };
                            let (i, j) = (x.wrapping_add_signed(di), y.wrapping_add_signed(dj));
                            assert!(i < SIDE && j < SIDE);
                            assert_eq!(source_texel(layer, i, j), [nx, ny]);
                        }
                    }
                }
            }
        }
    }

    fn actor() -> Library {
        let mut lib = Library::default();
        lib.meta.model_names.push("male-adult-12".into());
        lib.meta.people_models.push(0);
        lib.meta.player_model = 0;
        lib.meta.motion.person_group.push(0);
        lib.meta.motion.group_bind.push(vec![[0.; 3]; JOINTS.len()]);
        lib.models.push(GpuModel {
            class: CLASS_PERSON,
            joints: JOINTS.len() as u32,
            ..Default::default()
        });
        lib.meshes.push(GpuMesh {
            pad: [0, JOINTS.len() as u32, 0],
            ..Default::default()
        });
        lib.vertices.push(AgentVertex::default());
        lib.materials.push(AgentMaterial {
            flags: M_ATLAS,
            params: [1., 0., 1., 0.],
            ..Default::default()
        });
        lib.meta.atlas_res = ATLAS_RES;
        lib.atlases.push(Atlas {
            res: ATLAS_RES,
            bc_levels: ATLAS_LEVELS,
            ..Default::default()
        });
        lib
    }

    #[test]
    fn player_wardrobe_leaves_custom_rigs_and_materials_untouched() {
        let mut lib = actor();
        lib.models[0].joints = 12;
        assert!(!install_player_wardrobe(&mut lib).unwrap());
        lib.models[0].joints = JOINTS.len() as u32;
        lib.materials[0].params[3] = 7.;
        assert!(!install_player_wardrobe(&mut lib).unwrap());
        assert_eq!(lib.materials[0].params[3], 7.);
        assert_eq!(lib.atlases.len(), 1);
    }

    #[test]
    fn player_wardrobe_verified_jacket_retains_live_palette_and_mip_joins() {
        if root_from_env().is_none() {
            eprintln!(
                "rocketbox: no copy at {}; skipped",
                eo_data::external::PEOPLE.looked_in()
            );
            return;
        }
        let mut lib = actor();
        let mut expected = lib.materials[0];
        let started = std::time::Instant::now();
        assert!(install_player_wardrobe(&mut lib).unwrap());
        eprintln!("native wardrobe cook: {:?}", started.elapsed());
        assert!(!install_player_wardrobe(&mut lib).unwrap());
        assert_eq!(lib.atlases.len(), 1 + TILES);
        expected.params[3] = -257.;
        assert_eq!(lib.materials, [expected]);
        assert!(lib.install_player_live_rig().unwrap());
        let rig = lib.player_live_rig.as_ref().unwrap();
        assert_eq!(rig.joints, 55);
        let mesh = lib.meshes[lib.models[rig.model as usize].meshes[0] as usize];
        assert_eq!(lib.vertices[mesh.base_vertex as usize].tag & 0xffff, 0);
        assert_eq!(mesh.pad, [rig.palette, 55, 1]);
        for atlas in &lib.atlases[1..] {
            for map in 0..3 {
                let bytes: usize = (0..ATLAS_LEVELS)
                    .map(|m| bc_level_bytes(map, ATLAS_RES >> m))
                    .sum();
                assert_eq!(atlas.bc[map].len(), bytes);
            }
        }
        // Decode a shared mip on both sides of the internal boundary.
        // A transposed UV must not also transpose the normal's XY channels.
        for map in 0..2 {
            let mip = 2;
            let side = SIDE >> mip;
            let at: usize = (0..mip).map(|m| bc_level_bytes(map, ATLAS_RES >> m)).sum();
            let end = at + bc_level_bytes(map, side as u32);
            let decoded: Vec<_> = lib.atlases[1..]
                .iter()
                .map(|a| bc_level_rgba(map, &a.bc[map][at..end], side as u32))
                .collect();
            let mut error = 0usize;
            let mut samples = 0;
            for i in (0..2048).step_by(4) {
                for (u, v) in [(i, 1012), (1036, i)] {
                    let (layer, x, y) = address(u, v);
                    let a = 4 * ((x >> mip) + side * (y >> mip));
                    let b = 4 * ((u % SIDE >> mip) + side * (v % SIDE >> mip));
                    for c in 0..2 {
                        error += decoded[layer][a + c]
                            .abs_diff(decoded[u / SIDE + 2 * (v / SIDE)][b + c])
                            as usize;
                        samples += 1;
                    }
                }
            }
            assert!(
                error < 3 * samples,
                "map {map}: {error} across {samples} samples"
            );
        }
    }
}
