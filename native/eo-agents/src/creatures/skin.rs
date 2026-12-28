//! Read skinned animal GLBs and compress their material for the shared atlas.
use super::{Atlas, CookedTier, Glb, Mat4, Vec3};
use crate::{
    AgentVertex,
    skeleton::{ATLAS_LEVELS, ATLAS_RES},
};
use anyhow::{Context, Result, anyhow, bail, ensure};

fn index(value: &serde_json::Value, name: &str) -> Result<usize> {
    value[name].as_u64().map(|n| n as usize)
        .ok_or_else(|| anyhow!("creature GLB missing {name}"))
}

pub(crate) fn skin(body: &Glb, node_count: usize) -> Result<Vec<(usize, Mat4)>> {
    let [skin] = body.skins() else {
        bail!("creature GLB must have one skin")
    };
    let joints = skin["joints"]
        .as_array()
        .ok_or_else(|| anyhow!("creature skin has no joints"))?;
    let matrices = body.mat4s(index(skin, "inverseBindMatrices")?)?;
    ensure!(
        !joints.is_empty() && joints.len() <= 256 && joints.len() == matrices.len(),
        "invalid creature skin size"
    );
    joints
        .iter()
        .zip(matrices)
        .map(|(joint, matrix)| {
            let node = joint.as_u64().map_or(node_count, |n| n as usize);
            ensure!(
                node < node_count && matrix.iter().all(|v| v.is_finite()),
                "invalid creature inverse bind"
            );
            Ok((node, Mat4::from_cols_array(&matrix)))
        })
        .collect()
}

pub(crate) fn mesh(body: &Glb, joint_count: usize) -> Result<(CookedTier, usize)> {
    let node = body
        .nodes()
        .iter()
        .find(|node| node["skin"].as_u64() == Some(0))
        .ok_or_else(|| anyhow!("creature skin has no mesh"))?;
    let mesh = body
        .meshes()
        .get(index(node, "mesh")?)
        .ok_or_else(|| anyhow!("invalid creature mesh index"))?;
    let Some([p]) = mesh["primitives"].as_array().map(Vec::as_slice) else {
        bail!("creature must have one atlas primitive")
    };
    ensure!(
        p["mode"].as_u64().unwrap_or(4) == 4,
        "creature mesh must be triangles"
    );
    let attr = |name| index(&p["attributes"], name);
    let pos = body.floats(attr("POSITION")?)?;
    let normal = body.floats(attr("NORMAL")?)?;
    let uv = body.floats(attr("TEXCOORD_0")?)?;
    let joints = body.uints(attr("JOINTS_0")?)?;
    let weights = body.floats(attr("WEIGHTS_0")?)?;
    let count = pos.len();
    ensure!(
        count > 0 && [normal.len(), uv.len(), joints.len(), weights.len()] == [count; 4],
        "creature vertex counts differ"
    );
    let mut tier = CookedTier {
        min: [f32::MAX; 3],
        max: [f32::MIN; 3],
        ..Default::default()
    };
    for i in 0..count {
        let [x, y, z, _] = pos[i];
        let position = Vec3::new(x, y, z);
        ensure!(
            position.is_finite()
                && joints[i]
                    .iter()
                    .all(|&joint| (joint as usize) < joint_count),
            "invalid creature vertex"
        );
        tier.min = position.min(Vec3::from(tier.min)).to_array();
        tier.max = position.max(Vec3::from(tier.max)).to_array();
        let sum: f32 = weights[i].iter().sum();
        ensure!(
            sum.is_finite() && sum > 0.0 && weights[i].iter().all(|&w| w >= 0.0),
            "invalid creature skin weights"
        );
        let mut packed = weights[i].map(|weight| (255.0 * weight / sum).round() as i32);
        let largest = (0..4).max_by_key(|&j| packed[j]).unwrap();
        packed[largest] += 255 - packed.iter().sum::<i32>();
        let [nx, ny, nz, _] = normal[i];
        tier.vertices.push(AgentVertex {
            pos: position.to_array(),
            normal: crate::vehicles::pack_normal(Vec3::new(nx, ny, nz)),
            uv: std::array::from_fn(|j| (uv[i][j].clamp(0.0, 1.0) * 65535.0).round() as u16),
            joints: joints[i].map(|joint| joint as u8),
            weights: packed.map(|w| w as u8),
            tag: 0,
        });
    }
    tier.indices = body
        .uints(index(p, "indices")?)?
        .into_iter()
        .map(|v| v[0])
        .collect();
    ensure!(
        !tier.indices.is_empty()
            && tier.indices.len() % 3 == 0
            && tier.indices.iter().all(|&i| (i as usize) < count),
        "invalid creature triangle indices"
    );
    Ok((tier, index(p, "material")?))
}

pub(crate) fn atlas(body: &Glb, material: usize) -> Result<(Atlas, f32)> {
    let material = body
        .materials()
        .get(material)
        .ok_or_else(|| anyhow!("invalid creature material"))?;
    let pbr = &material["pbrMetallicRoughness"];
    let normal = &material["normalTexture"];
    let albedo = decode_texture(body, index(&pbr["baseColorTexture"], "index")?)?;
    let normal_map = decode_texture(body, index(normal, "index")?)?;
    let orm = decode_texture(body, index(&pbr["metallicRoughnessTexture"], "index")?)?;
    let factors = [
        material["occlusionTexture"]["strength"].as_f64().unwrap_or(
            if material["occlusionTexture"].is_object() {
                1.0
            } else {
                0.0
            },
        ) as f32,
        pbr["roughnessFactor"].as_f64().unwrap_or(1.0) as f32,
        pbr["metallicFactor"].as_f64().unwrap_or(1.0) as f32,
    ];
    let mask = material["alphaMode"].as_str() == Some("MASK");
    Ok((
        material_atlas([albedo, normal_map, orm], mask, factors),
        normal["scale"].as_f64().unwrap_or(1.0) as f32,
    ))
}

fn decode_texture(body: &Glb, texture: usize) -> Result<(u32, u32, Vec<u8>)> {
    let (mime, bytes) = body.texture_bytes(texture)?;
    if mime == "image/jpeg" {
        let (w, h, rgb) = eo_assets::jpeg::decode_rgb(&bytes)?;
        return Ok((
            w as u32,
            h as u32,
            rgb.chunks_exact(3)
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect(),
        ));
    }
    ensure!(mime == "image/png", "unsupported creature texture {mime}");
    let mut decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info()?;
    let mut buf = vec![
        0;
        reader
            .output_buffer_size()
            .context("creature texture too large")?
    ];
    let info = reader.next_frame(&mut buf)?;
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => buf
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        _ => bail!("unsupported creature PNG colour type {:?}", info.color_type),
    };
    Ok((info.width, info.height, rgba))
}
fn srgb_lut() -> [f32; 256] {
    let mut l = [0f32; 256];
    for (i, v) in l.iter_mut().enumerate() {
        *v = crate::srgb_to_linear(i as f32 / 255.0);
    }
    l
}

fn to_srgb8(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let s = if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

/// Area resample of an RGBA image (linear-light colour for `srgb`), to `d` x `d`.
fn resample(src: &[u8], w: u32, h: u32, d: u32, srgb: bool, lut: &[f32; 256]) -> Vec<[f32; 4]> {
    let (w, h, d) = (w as usize, h as usize, d as usize);
    let fetch = |x: usize, y: usize, c: usize| -> f32 {
        let b = src[(y * w + x) * 4 + c];
        if srgb && c < 3 {
            lut[b as usize]
        } else {
            b as f32 / 255.0
        }
    };
    // Separable box of the footprint, fractional at the edges.
    let weights = |n: usize, m: usize| -> Vec<Vec<(usize, f32)>> {
        let s = n as f32 / m as f32;
        (0..m)
            .map(|o| {
                let (a, b) = (o as f32 * s, (o + 1) as f32 * s);
                let mut v = vec![];
                let mut i = a.floor() as usize;
                while (i as f32) < b && i < n {
                    let cov = (b.min(i as f32 + 1.0) - a.max(i as f32)).max(0.0);
                    if cov > 0.0 {
                        v.push((i, cov / s));
                    }
                    i += 1;
                }
                v
            })
            .collect()
    };
    let wx = weights(w, d);
    let wy = weights(h, d);
    let mut rows = vec![[0f32; 4]; d * h];
    for y in 0..h {
        for (ox, ws) in wx.iter().enumerate() {
            let mut acc = [0f32; 4];
            for &(x, k) in ws {
                for (c, a) in acc.iter_mut().enumerate() {
                    *a += fetch(x, y, c) * k;
                }
            }
            rows[y * d + ox] = acc;
        }
    }
    let mut out = vec![[0f32; 4]; d * d];
    for (oy, ws) in wy.iter().enumerate() {
        for ox in 0..d {
            let mut acc = [0f32; 4];
            for &(y, k) in ws {
                let r = rows[y * d + ox];
                for c in 0..4 {
                    acc[c] += r[c] * k;
                }
            }
            out[oy * d + ox] = acc;
        }
    }
    out
}
/// Linear-space float maps of the atlas before compression.
struct Planes {
    albedo: Vec<[f32; 4]>,
    normal: Vec<[f32; 3]>,
    orm: Vec<[f32; 3]>,
    cutout: Vec<bool>,
}

/// Preserve coverage when reducing cutout fur.
pub(crate) fn material_atlas(
    maps: [(u32, u32, Vec<u8>); 3],
    masked: bool,
    orm_factors: [f32; 3],
) -> Atlas {
    let [albedo, normal, orm] = maps;
    let lut = srgb_lut();
    let resize =
        |(w, h, rgba): (u32, u32, Vec<u8>), srgb| resample(&rgba, w, h, ATLAS_RES, srgb, &lut);
    let mut albedo = resize(albedo, true);
    if !masked {
        for texel in &mut albedo {
            texel[3] = 1.0;
        }
    }
    let normal = resize(normal, false)
        .into_iter()
        .map(|[r, g, b, _]| {
            (Vec3::new(r, g, b) * 2.0 - Vec3::ONE)
                .normalize_or(Vec3::Z)
                .to_array()
        })
        .collect();
    let orm = resize(orm, false)
        .into_iter()
        .map(|[r, g, b, _]| {
            [
                1.0 + (r - 1.0) * orm_factors[0],
                g * orm_factors[1],
                b * orm_factors[2],
            ]
        })
        .collect();
    let cutout = vec![masked; albedo.len()];
    compress_planes(Planes {
        albedo,
        normal,
        orm,
        cutout,
    })
}

/// The BC mip chains of one atlas (alpha coverage of the cutout kept per level).
fn compress_planes(p: Planes) -> Atlas {
    let mut albedo = p.albedo;
    let mut normal = p.normal;
    let mut orm = p.orm;
    let mut cut = p.cutout;
    let mut res = ATLAS_RES as usize;
    let coverage = |a: &[[f32; 4]], c: &[bool]| -> f32 {
        let (mut n, mut k) = (0usize, 0usize);
        for (v, &m) in a.iter().zip(c) {
            if m {
                n += 1;
                k += (v[3] >= 0.5) as usize;
            }
        }
        if n == 0 { -1.0 } else { k as f32 / n as f32 }
    };
    let target = coverage(&albedo, &cut);
    let mut maps: [Vec<u8>; 3] = [vec![], vec![], vec![]];
    for level in 0..ATLAS_LEVELS {
        if level > 0 {
            let n = res / 2;
            let mut a2 = vec![[0f32; 4]; n * n];
            let mut n2 = vec![[0f32; 3]; n * n];
            let mut o2 = vec![[0f32; 3]; n * n];
            let mut c2 = vec![false; n * n];
            for y in 0..n {
                for x in 0..n {
                    let ids = [
                        (2 * y) * res + 2 * x,
                        (2 * y) * res + 2 * x + 1,
                        (2 * y + 1) * res + 2 * x,
                        (2 * y + 1) * res + 2 * x + 1,
                    ];
                    let d = y * n + x;
                    for i in ids {
                        for c in 0..4 {
                            a2[d][c] += albedo[i][c] * 0.25;
                        }
                        for c in 0..3 {
                            n2[d][c] += normal[i][c] * 0.25;
                            o2[d][c] += orm[i][c] * 0.25;
                        }
                        c2[d] |= cut[i];
                    }
                    n2[d] = Vec3::from(n2[d]).normalize_or(Vec3::Z).to_array();
                }
            }
            albedo = a2;
            normal = n2;
            orm = o2;
            cut = c2;
            res = n;
            if target > 0.0 {
                // Scale the cutout alpha so the share of texels kept matches level 0.
                let (mut lo, mut hi) = (0.25f32, 8.0f32);
                for _ in 0..20 {
                    let mid = 0.5 * (lo + hi);
                    let (mut n, mut k) = (0usize, 0usize);
                    for (v, &m) in albedo.iter().zip(&cut) {
                        if m {
                            n += 1;
                            k += (v[3] * mid >= 0.5) as usize;
                        }
                    }
                    if (k as f32 / n.max(1) as f32) < target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let f = 0.5 * (lo + hi);
                for (v, &m) in albedo.iter_mut().zip(&cut) {
                    if m {
                        v[3] = (v[3] * f).min(1.0);
                    }
                }
            }
        }
        let px = res * res;
        let mut a8 = vec![0u8; px * 4];
        let mut n8 = vec![0u8; px * 4];
        let mut o8 = vec![0u8; px * 4];
        for i in 0..px {
            let a = albedo[i];
            a8[i * 4] = to_srgb8(a[0]);
            a8[i * 4 + 1] = to_srgb8(a[1]);
            a8[i * 4 + 2] = to_srgb8(a[2]);
            a8[i * 4 + 3] = (a[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let nn = normal[i];
            n8[i * 4] = ((nn[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            n8[i * 4 + 1] = ((nn[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            n8[i * 4 + 2] = ((nn[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            n8[i * 4 + 3] = 255;
            for c in 0..3 {
                o8[i * 4 + c] = (orm[i][c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
            o8[i * 4 + 3] = 255;
        }
        let fit =
            |fmt: texpresso::Format, src: &[u8], algo: texpresso::Algorithm, out: &mut Vec<u8>| {
                let mut buf = vec![0u8; fmt.compressed_size(res, res)];
                fmt.compress(
                    src,
                    res,
                    res,
                    texpresso::Params {
                        algorithm: algo,
                        ..Default::default()
                    },
                    &mut buf,
                );
                out.extend_from_slice(&buf);
            };
        let algo = if level <= 1 {
            texpresso::Algorithm::ClusterFit
        } else {
            texpresso::Algorithm::RangeFit
        };
        fit(texpresso::Format::Bc3, &a8, algo, &mut maps[0]);
        fit(
            texpresso::Format::Bc5,
            &n8,
            texpresso::Algorithm::RangeFit,
            &mut maps[1],
        );
        fit(
            texpresso::Format::Bc1,
            &o8,
            texpresso::Algorithm::RangeFit,
            &mut maps[2],
        );
    }
    Atlas {
        res: ATLAS_RES,
        maps: [vec![], vec![], vec![]],
        bc: maps,
        bc_levels: ATLAS_LEVELS,
    }
}
