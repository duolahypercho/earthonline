//! A reader for the packed people GLBs (`people` source): the glTF JSON and
//! binary chunk, buffer views compressed with `EXT_meshopt_compression`
//! (decoded with meshoptimizer's own decoder, which is safe for untrusted
//! input), accessors quantized per `KHR_mesh_quantization`, and images in
//! `EXT_texture_webp` (decoded by `image-webp`). Everything is bounds checked:
//! these files are downloaded data. No file outside the GLB is ever read.

use anyhow::{Result, anyhow, bail};
use serde_json::Value;
use std::borrow::Cow;

/// Largest vertex or index count, and image side, this reader accepts.
const MAX_COUNT: usize = 4_000_000;
const MAX_IMAGE: u32 = 4096;

pub struct Glb {
    pub json: Value,
    bin: Vec<u8>,
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| anyhow!("GLB truncated"))
}

fn uint(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(|x| x.as_u64()).map(|x| x as usize)
}

impl Glb {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if u32_at(bytes, 0)? != 0x4654_6c67 || u32_at(bytes, 4)? != 2 {
            bail!("not a glTF 2 binary");
        }
        let total = (u32_at(bytes, 8)? as usize).min(bytes.len());
        let jlen = u32_at(bytes, 12)? as usize;
        if u32_at(bytes, 16)? != 0x4e4f_534a || 20 + jlen > total {
            bail!("GLB without a JSON chunk");
        }
        let json: Value = serde_json::from_slice(&bytes[20..20 + jlen])?;
        let mut at = 20 + jlen;
        let mut bin = vec![];
        if at + 8 <= total {
            let blen = u32_at(bytes, at)? as usize;
            if u32_at(bytes, at + 4)? == 0x004e_4942 && at + 8 + blen <= total {
                bin = bytes[at + 8..at + 8 + blen].to_vec();
            }
            at += 8 + blen;
        }
        let _ = at;
        // Only the GLB's own binary chunk: a buffer with a URI is refused.
        if let Some(bufs) = json.get("buffers").and_then(|b| b.as_array()) {
            for (i, b) in bufs.iter().enumerate() {
                if b.get("uri").is_some() {
                    bail!("buffer {i} names an external URI");
                }
            }
        }
        Ok(Glb { json, bin })
    }

    fn arr(&self, key: &str) -> &[Value] {
        self.json.get(key).and_then(|v| v.as_array()).map(|v| v.as_slice()).unwrap_or(&[])
    }

    pub fn nodes(&self) -> &[Value] {
        self.arr("nodes")
    }
    pub fn materials(&self) -> &[Value] {
        self.arr("materials")
    }
    pub fn meshes(&self) -> &[Value] {
        self.arr("meshes")
    }
    pub fn skins(&self) -> &[Value] {
        self.arr("skins")
    }

    /// A buffer view's bytes (meshopt-decoded when compressed).
    pub fn view(&self, i: usize) -> Result<Cow<'_, [u8]>> {
        let bv = self.arr("bufferViews").get(i).ok_or_else(|| anyhow!("bufferView {i} missing"))?;
        if let Some(m) = bv.get("extensions").and_then(|e| e.get("EXT_meshopt_compression")) {
            if uint(m, "buffer").unwrap_or(0) != 0 {
                bail!("meshopt data outside the binary chunk");
            }
            let off = uint(m, "byteOffset").unwrap_or(0);
            let len = uint(m, "byteLength").ok_or_else(|| anyhow!("meshopt view without byteLength"))?;
            let stride = uint(m, "byteStride").ok_or_else(|| anyhow!("meshopt view without byteStride"))?;
            let count = uint(m, "count").ok_or_else(|| anyhow!("meshopt view without count"))?;
            let src = self.bin.get(off..off + len).ok_or_else(|| anyhow!("meshopt view outside the binary chunk"))?;
            if count > MAX_COUNT || stride == 0 || stride > 256 {
                bail!("meshopt view of {count} x {stride} bytes refused");
            }
            let mut out = vec![0u8; count * stride];
            let mode = m.get("mode").and_then(|x| x.as_str()).unwrap_or("ATTRIBUTES");
            // SAFETY: `out` holds count * stride bytes, as each decoder writes; the
            // decoders validate their input (meshoptimizer: safe for untrusted data).
            let rc = unsafe {
                match mode {
                    "ATTRIBUTES" => {
                        if stride % 4 != 0 {
                            bail!("meshopt attribute stride {stride}");
                        }
                        meshopt::ffi::meshopt_decodeVertexBuffer(out.as_mut_ptr().cast(), count, stride, src.as_ptr(), src.len())
                    }
                    "TRIANGLES" | "INDICES" if stride == 2 || stride == 4 => {
                        if mode == "TRIANGLES" {
                            meshopt::ffi::meshopt_decodeIndexBuffer(out.as_mut_ptr().cast(), count, stride, src.as_ptr(), src.len())
                        } else {
                            meshopt::ffi::meshopt_decodeIndexSequence(out.as_mut_ptr().cast(), count, stride, src.as_ptr(), src.len())
                        }
                    }
                    other => bail!("meshopt mode {other} (stride {stride})"),
                }
            };
            if rc != 0 {
                bail!("meshopt decode failed ({rc})");
            }
            match m.get("filter").and_then(|x| x.as_str()).unwrap_or("NONE") {
                "NONE" => {}
                // SAFETY: in place over the decoded buffer with its own stride and count.
                "OCTAHEDRAL" if stride == 4 || stride == 8 => unsafe { meshopt::ffi::meshopt_decodeFilterOct(out.as_mut_ptr().cast(), count, stride) },
                "QUATERNION" if stride == 8 => unsafe { meshopt::ffi::meshopt_decodeFilterQuat(out.as_mut_ptr().cast(), count, stride) },
                "EXPONENTIAL" => unsafe { meshopt::ffi::meshopt_decodeFilterExp(out.as_mut_ptr().cast(), count, stride) },
                "COLOR" if stride == 4 || stride == 8 => unsafe { meshopt::ffi::meshopt_decodeFilterColor(out.as_mut_ptr().cast(), count, stride) },
                f => bail!("meshopt filter {f} with stride {stride}"),
            }
            return Ok(Cow::Owned(out));
        }
        if uint(bv, "buffer").unwrap_or(0) != 0 {
            bail!("bufferView {i} outside the binary chunk");
        }
        let off = uint(bv, "byteOffset").unwrap_or(0);
        let len = uint(bv, "byteLength").ok_or_else(|| anyhow!("bufferView {i} without byteLength"))?;
        self.bin.get(off..off + len).map(Cow::Borrowed).ok_or_else(|| anyhow!("bufferView {i} outside the binary chunk"))
    }

    fn view_stride(&self, i: usize) -> Option<usize> {
        let bv = self.arr("bufferViews").get(i)?;
        bv.get("extensions").and_then(|e| e.get("EXT_meshopt_compression")).and_then(|m| uint(m, "byteStride")).or_else(|| uint(bv, "byteStride"))
    }

    /// An accessor as floats, up to 4 components a row (normalized integers
    /// mapped as glTF defines; other integers as their value).
    pub fn floats(&self, acc: usize) -> Result<Vec<[f32; 4]>> {
        let a = self.arr("accessors").get(acc).ok_or_else(|| anyhow!("accessor {acc} missing"))?;
        if a.get("sparse").is_some() {
            bail!("sparse accessor {acc}");
        }
        let count = uint(a, "count").ok_or_else(|| anyhow!("accessor {acc} without count"))?;
        if count > MAX_COUNT {
            bail!("accessor {acc}: {count} elements");
        }
        let n = match a.get("type").and_then(|t| t.as_str()).unwrap_or("") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            t => bail!("accessor type {t}"),
        };
        let ct = uint(a, "componentType").unwrap_or(0);
        let size = match ct {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            c => bail!("component type {c}"),
        };
        let norm = a.get("normalized").and_then(|x| x.as_bool()).unwrap_or(false);
        let Some(bv) = uint(a, "bufferView") else { return Ok(vec![[0.0; 4]; count]) };
        let data = self.view(bv)?;
        let stride = self.view_stride(bv).unwrap_or(n * size);
        let off = uint(a, "byteOffset").unwrap_or(0);
        if count > 0 && off + (count - 1) * stride + n * size > data.len() {
            bail!("accessor {acc} runs past its view");
        }
        let read = |at: usize| -> f32 {
            let b = &data[at..at + size];
            match (ct, norm) {
                (5120, true) => (b[0] as i8 as f32 / 127.0).max(-1.0),
                (5120, false) => b[0] as i8 as f32,
                (5121, true) => b[0] as f32 / 255.0,
                (5121, false) => b[0] as f32,
                (5122, true) => (i16::from_le_bytes([b[0], b[1]]) as f32 / 32767.0).max(-1.0),
                (5122, false) => i16::from_le_bytes([b[0], b[1]]) as f32,
                (5123, true) => u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0,
                (5123, false) => u16::from_le_bytes([b[0], b[1]]) as f32,
                (5125, _) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            }
        };
        if n == 16 {
            bail!("use mat4s() for accessor {acc}");
        }
        Ok((0..count)
            .map(|k| {
                let mut v = [0.0; 4];
                for (c, slot) in v.iter_mut().enumerate().take(n) {
                    *slot = read(off + k * stride + c * size);
                }
                v
            })
            .collect())
    }

    /// An integer accessor (indices, joints), up to 4 components a row.
    pub fn uints(&self, acc: usize) -> Result<Vec<[u32; 4]>> {
        let a = self.arr("accessors").get(acc).ok_or_else(|| anyhow!("accessor {acc} missing"))?;
        if a.get("normalized").and_then(|x| x.as_bool()).unwrap_or(false) {
            bail!("integer accessor {acc} is normalized");
        }
        Ok(self.floats(acc)?.into_iter().map(|v| v.map(|c| c as u32)).collect())
    }

    /// A MAT4 float accessor (inverse bind matrices), column-major.
    pub fn mat4s(&self, acc: usize) -> Result<Vec<[f32; 16]>> {
        let a = self.arr("accessors").get(acc).ok_or_else(|| anyhow!("accessor {acc} missing"))?;
        if a.get("type").and_then(|t| t.as_str()) != Some("MAT4") || uint(a, "componentType") != Some(5126) {
            bail!("accessor {acc} is not a float MAT4");
        }
        let count = uint(a, "count").unwrap_or(0);
        let bv = uint(a, "bufferView").ok_or_else(|| anyhow!("MAT4 accessor without a view"))?;
        let data = self.view(bv)?;
        let stride = self.view_stride(bv).unwrap_or(64);
        let off = uint(a, "byteOffset").unwrap_or(0);
        if count > 4096 || (count > 0 && off + (count - 1) * stride + 64 > data.len()) {
            bail!("MAT4 accessor {acc} runs past its view");
        }
        Ok((0..count)
            .map(|k| {
                let mut m = [0f32; 16];
                for (c, slot) in m.iter_mut().enumerate() {
                    let at = off + k * stride + c * 4;
                    *slot = f32::from_le_bytes(data[at..at + 4].try_into().unwrap());
                }
                m
            })
            .collect())
    }

    pub(crate) fn texture_bytes(&self, texture: usize) -> Result<(&str, Cow<'_, [u8]>)> {
        let t = self.arr("textures").get(texture).ok_or_else(|| anyhow!("texture {texture} missing"))?;
        let src = t.get("extensions").and_then(|e| e.get("EXT_texture_webp")).and_then(|w| uint(w, "source")).or_else(|| uint(t, "source")).ok_or_else(|| anyhow!("texture {texture} without a source"))?;
        let im = self.arr("images").get(src).ok_or_else(|| anyhow!("image {src} missing"))?;
        if im.get("uri").is_some() {
            bail!("image {src} names an external URI");
        }
        let bv = uint(im, "bufferView").ok_or_else(|| anyhow!("image {src} without a buffer view"))?;
        Ok((im.get("mimeType").and_then(|m| m.as_str()).unwrap_or(""), self.view(bv)?))
    }

    /// The image a texture samples (`EXT_texture_webp` source, else `source`), as RGBA8.
    pub fn texture_rgba(&self, texture: usize) -> Result<(u32, u32, Vec<u8>)> {
        let (mime, bytes) = self.texture_bytes(texture)?;
        match mime {
            "image/webp" => decode_webp(&bytes),
            "image/png" => decode_png_rgba(&bytes),
            "" if bytes.starts_with(b"\x89PNG\r\n\x1a\n") => decode_png_rgba(&bytes),
            m => bail!("texture {texture}: {m} is not decoded here"),
        }
    }
}

/// Decode a PNG byte slice (RGB, RGBA, Grayscale, Indexed, 8-bit or 16-bit) into RGBA8.
pub fn decode_png_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().map_err(|e| anyhow!("png header: {e}"))?;
    let info = reader.info();
    let (w, h) = (info.width, info.height);
    if w == 0 || h == 0 || w > MAX_IMAGE || h > MAX_IMAGE {
        bail!("png {w}x{h} refused");
    }
    let buf_size = reader.output_buffer_size().ok_or_else(|| anyhow!("png output size overflow"))?;
    let mut buf = vec![0u8; buf_size];
    let out = reader.next_frame(&mut buf).map_err(|e| anyhow!("png frame: {e}"))?;
    let src = &buf[..out.buffer_size()];
    let px = (w as usize) * (h as usize);
    let rgba = match out.color_type {
        png::ColorType::Rgba => src[..px * 4].to_vec(),
        png::ColorType::Rgb => src[..px * 3].chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        png::ColorType::GrayscaleAlpha => src[..px * 2].chunks_exact(2).flat_map(|c| [c[0], c[0], c[0], c[1]]).collect(),
        png::ColorType::Grayscale => src[..px].iter().flat_map(|&g| [g, g, g, 255]).collect(),
        other => bail!("png color type {other:?} unsupported"),
    };
    Ok((w, h, rgba))
}

fn decode_webp(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes)).map_err(|e| anyhow!("webp: {e}"))?;
    let (w, h) = dec.dimensions();
    if w == 0 || h == 0 || w > MAX_IMAGE || h > MAX_IMAGE || dec.is_animated() {
        bail!("webp {w}x{h} refused");
    }
    dec.set_memory_limit(64 << 20);
    let n = dec.output_buffer_size().ok_or_else(|| anyhow!("webp too large"))?;
    let mut buf = vec![0u8; n];
    dec.read_image(&mut buf).map_err(|e| anyhow!("webp: {e}"))?;
    let px = (w * h) as usize;
    let rgba = if dec.has_alpha() { buf } else { buf[..px * 3].chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect() };
    Ok((w, h, rgba))
}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    use anyhow::{Context, ensure};
    use eo_data::external::{PEOPLE, PEOPLE_MOTIONS};
    use glam::{DVec2, DVec3};
    use std::collections::BTreeSet;
    use std::fs;

    fn check_primitive(g: &Glb, p: &Value) -> Result<()> {
        ensure!(uint(p, "mode").unwrap_or(4) == 4, "expected triangle list");
        let attrs = &p["attributes"];
        let pos = uint(attrs, "POSITION").context("missing POSITION")?;
        let vertices = uint(&g.json["accessors"][pos], "count").context("missing POSITION count")?;
        ensure!(vertices > 0, "empty POSITION");
        let mut mapped_set = None;
        if let Some(id) = uint(p, "material") {
            let material = g.json["materials"].get(id).context("missing material")?;
            let pbr = &material["pbrMetallicRoughness"];
            for (owner, slot) in [
                (pbr, "baseColorTexture"), (pbr, "metallicRoughnessTexture"),
                (material, "normalTexture"), (material, "emissiveTexture"), (material, "occlusionTexture"),
            ] {
                let Some(texture) = owner.get(slot) else { continue };
                let set = format!("TEXCOORD_{}", uint(texture, "texCoord").unwrap_or(0));
                ensure!(attrs.get(&set).is_some(), "{slot} needs {set}");
                if slot == "normalTexture" {
                    mapped_set = Some(set);
                }
            }
        }
        let mut positions = Vec::new();
        let mut uv = None;
        // The packed reader decodes quantized and filtered data. Check its
        // actual output, including the deltas applied by facial animation.
        let groups = std::iter::once(attrs).chain(p["targets"].as_array().into_iter().flatten());
        for (group_index, group) in groups.enumerate() {
            for (name, id) in group.as_object().context("invalid attribute map")? {
                let id = id.as_u64().context("invalid attribute accessor")? as usize;
                let a = &g.json["accessors"][id];
                let shape = a["type"].as_str().context("missing attribute type")?;
                let valid = match name.as_str() {
                    "POSITION" | "NORMAL" => shape == "VEC3",
                    "TANGENT" if group_index == 0 => shape == "VEC4",
                    "TANGENT" => shape == "VEC3",
                    n if n.starts_with("TEXCOORD_") => shape == "VEC2",
                    n if n.starts_with("COLOR_") => matches!(shape, "VEC3" | "VEC4"),
                    n if n.starts_with("JOINTS_") || n.starts_with("WEIGHTS_") => shape == "VEC4",
                    _ => true,
                };
                ensure!(valid, "invalid {name} type {shape}");
                ensure!(uint(a, "count") == Some(vertices), "{name} count differs from POSITION");
                if name.starts_with("JOINTS_") {
                    ensure!(matches!(uint(a, "componentType"), Some(5121 | 5123)), "invalid joint format");
                    g.uints(id)?;
                } else {
                    let values = g.floats(id)?;
                    ensure!(values.iter().flatten().all(|v| v.is_finite()), "non-finite {name} in accessor {id}");
                    if group_index == 0 && name == "POSITION" {
                        positions = values;
                    } else if group_index == 0 && mapped_set.as_ref() == Some(name) {
                        uv = Some(values);
                    }
                }
            }
        }
        ensure!(mapped_set.is_none() || uv.is_some(), "missing UVs for normal map");
        let indices: Vec<usize> = if p.get("indices").is_some() {
            let id = uint(p, "indices").context("invalid index accessor")?;
            let a = &g.json["accessors"][id];
            ensure!(a["type"] == "SCALAR" && matches!(uint(a, "componentType"), Some(5121 | 5123 | 5125)), "invalid index format");
            g.uints(id)?.into_iter().map(|i| i[0] as usize).collect()
        } else {
            (0..vertices).collect()
        };
        let count = indices.len();
        ensure!(indices.iter().all(|&i| i < vertices), "index outside {vertices} local vertices");
        ensure!(count > 0 && count % 3 == 0, "{count} indices do not form complete triangles");
        // A few collapsed faces are legitimate at poles and seams. At least
        // one face must be drawable and, if normal mapped, have a UV area.
        for &[i, j, k] in indices.as_chunks::<3>().0 {
            let [a, b, c] = [i, j, k].map(|v| DVec3::from_slice(&positions[v].map(f64::from)));
            if (b - a).cross(c - a) == DVec3::ZERO {
                continue;
            }
            let Some(uv) = &uv else { return Ok(()) };
            let [a, b, c] = [i, j, k].map(|v| DVec2::from_slice(&uv[v].map(f64::from)));
            if (b - a).perp_dot(c - a) != 0.0 {
                return Ok(());
            }
        }
        bail!("no drawable triangle with usable geometry and normal-map coordinates")
    }

    fn check_geometry(g: &Glb, motion: bool) -> Result<usize> {
        if g.meshes().is_empty() {
            ensure!(motion && !g.arr("animations").is_empty(), "missing meshes");
            return Ok(0);
        }
        let mut count = 0;
        for (m, mesh) in g.meshes().iter().enumerate() {
            let primitives = mesh["primitives"].as_array().context("missing primitives")?;
            ensure!(!primitives.is_empty(), "mesh {m} has no primitives");
            for (i, p) in primitives.iter().enumerate() {
                check_primitive(g, p).with_context(|| format!("mesh {m} primitive {i}"))?;
                count += 1;
            }
        }
        Ok(count)
    }

    #[test]
    fn optional_meshopt_geometry() -> Result<()> {
        let repo = eo_data::DataPaths::discover()?.repo_root;
        for set in [PEOPLE, PEOPLE_MOTIONS] {
            let roots = [set.resolve(None, Some(&repo)), set.root()];
            let mut dirs: BTreeSet<_> = roots.into_iter().flatten().filter(|p| p.is_dir()).collect();
            let (mut files, mut primitives) = (0, 0);
            while let Some(dir) = dirs.pop_first() {
                for entry in fs::read_dir(dir)? {
                    let entry = entry?;
                    let path = entry.path();
                    if entry.file_type()?.is_dir() {
                        dirs.insert(path);
                    } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
                        let g = Glb::parse(&fs::read(&path)?).with_context(|| path.display().to_string())?;
                        if g.arr("bufferViews").iter().any(|v| v["extensions"].get("EXT_meshopt_compression").is_some()) {
                            primitives += check_geometry(&g, set == PEOPLE_MOTIONS).with_context(|| path.display().to_string())?;
                            files += 1;
                        }
                    }
                }
            }
            if files == 0 {
                eprintln!("skipping optional {} geometry, no packed GLBs in {}", set.dir, set.looked_in());
            } else {
                eprintln!("{} geometry checked {files} packed GLBs, {primitives} primitives", set.dir);
            }
        }
        Ok(())
    }

    #[test]
    fn checks_decoded_geometry_even_without_optional_files() {
        use serde_json::json;
        let vertices = [[0_f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let mut bin = meshopt::encode_vertex_buffer(&vertices).unwrap();
        let start = bin.len();
        bin.extend([0, 1, 2]);
        let json = json!({
            "bufferViews":[
                {"extensions":{"EXT_meshopt_compression":{"byteLength":start,"count":3,"byteStride":12,"mode":"ATTRIBUTES"}}},
                {"byteOffset":start,"byteLength":3}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
                {"bufferView":1,"componentType":5121,"count":3,"type":"SCALAR"}
            ],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]
        });
        let mut g = Glb { json, bin };
        assert_eq!(check_geometry(&g, false).unwrap(), 1);
        g.json["meshes"][0]["primitives"][0]["material"] = json!(0);
        g.json["materials"] = json!([{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":1}}}]);
        let err = check_geometry(&g, false).unwrap_err();
        assert!(format!("{err:#}").contains("baseColorTexture needs TEXCOORD_1"));
        g.json["materials"] = json!([{}]);
        g.bin[start + 2] = 3;
        assert!(check_geometry(&g, false).is_err());
        g.bin[start + 2] = 1;
        assert!(check_geometry(&g, false).is_err());
        g.json = json!({"animations":[{}]});
        assert_eq!(check_geometry(&g, true).unwrap(), 0);
        assert!(check_geometry(&g, false).is_err());
    }
}
