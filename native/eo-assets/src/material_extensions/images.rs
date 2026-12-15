//! Image sources available to the verified GLB cook.
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

/// A content pin carried by the verified GLB itself (image.extras.sha256).
/// Cache hits must recheck every external file used to build the model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExternalImage {
    name: String,
    sha256: String,
}

impl ExternalImage {
    pub fn read(&self, directory: &Path) -> Result<Vec<u8>> {
        ensure!(self.sha256.len() == 64 && self.sha256.bytes().all(|c| c.is_ascii_hexdigit()), "invalid image SHA-256");
        ensure!(!self.name.contains([':', '\\', '?', '#']) && !self.name.chars().any(char::is_control),
            "expected local relative image URI");
        let base = directory.canonicalize()?;
        let mut path = base.clone();
        for part in self.name.split('/') {
            ensure!(!part.is_empty() && part != "..", "invalid relative image path");
            if part == "." { continue; }
            path.push(part);
            let entry = fs::symlink_metadata(&path)?;
            ensure!(!entry.is_symlink(), "image path must not cross a symlink");
        }
        ensure!(path.canonicalize()?.starts_with(base) && path.is_file(), "image must be a local file");
        let bytes = fs::read(&path)?;
        ensure!(crate::glb::sha256_hex(&bytes).eq_ignore_ascii_case(&self.sha256),
            "material image {} SHA-256 mismatch", self.name);
        Ok(bytes)
    }
}

pub(crate) enum MapSource<'a> {
    All,
    ExtensionsOnly,
    Verified(&'a Path, &'a mut Vec<ExternalImage>),
}

// A URI is decoded exactly once, before applying the relative-path policy.
fn unescape(s: &str) -> Result<Vec<u8>> {
    let mut bytes = s.bytes();
    let mut out = Vec::with_capacity(s.len());
    while let Some(c) = bytes.next() {
        if c == b'%' {
            let mut hex = || bytes.next().and_then(|c| (c as char).to_digit(16)).context("invalid URI escape");
            out.push((hex()? * 16 + hex()?) as u8);
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn base64(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let mut bits = 0u32;
    let mut count = 0;
    let mut padding = 0;
    for &ch in bytes {
        if ch == b'=' {
            padding += 1;
            continue;
        }
        ensure!(padding == 0, "misplaced base64 padding");
        let value = match ch {
            b'A'..=b'Z' => ch - b'A',
            b'a'..=b'z' => ch - b'a' + 26,
            b'0'..=b'9' => ch - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => bail!("invalid image base64"),
        };
        bits = (bits << 6) | u32::from(value);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    ensure!(count <= 4 && (padding == 0 || padding * 2 == count) && bits & ((1 << count) - 1) == 0,
        "invalid trailing image base64");
    Ok(out)
}

fn data_uri(uri: &str) -> Result<(u32, u32, Vec<u8>)> {
    let (header, body) = uri.split_once(',').context("missing image data")?;
    let mime = header.strip_suffix(";base64").unwrap_or(header);
    ensure!(matches!(mime, "image/png" | "image/jpeg"), "unsupported glTF image data type");
    let mut bytes = unescape(body)?;
    if mime != header { bytes = base64(&bytes)?; }
    crate::interiors::decode_embedded_image_rgba(&bytes, mime)
}

pub(super) fn decode_image(
    doc: &gltf::Document, blob: &[u8], index: usize, source: &mut MapSource<'_>,
) -> Result<(u32, u32, Vec<u8>)> {
    let image = doc.as_json().images.get(index).context("invalid glTF image index")?;
    let mime = image.mime_type.as_ref().map(|m| m.0.as_str());
    if let Some(uri) = &image.uri {
        ensure!(image.buffer_view.is_none(), "glTF image cannot specify both URI and buffer view");
        if let Some(data) = uri.strip_prefix("data:") {
            return data_uri(data);
        }
        let MapSource::Verified(directory, dependencies) = source else {
            bail!("external images require a verified file-based GLB");
        };
        let extras = image.extras.as_ref().context("local glTF image requires extras.sha256")?;
        #[derive(Deserialize)]
        struct Pin { sha256: String }
        let pin: Pin = serde_json::from_str(extras.get())?;
        let file = ExternalImage { name: String::from_utf8(unescape(uri)?)?, sha256: pin.sha256 };
        let bytes = file.read(directory)?;
        dependencies.push(file);
        return crate::interiors::decode_embedded_image_rgba(&bytes, mime.unwrap_or_default());
    }
    let view = image.buffer_view.as_ref().context("missing glTF image source")?;
    let view = doc.views().nth(view.value()).context("invalid image buffer view")?;
    ensure!(matches!(view.buffer().source(), gltf::buffer::Source::Bin), "expected embedded image buffer");
    let end = view.offset().checked_add(view.length()).context("image range overflow")?;
    let bytes = blob.get(view.offset()..end).context("truncated image")?;
    crate::interiors::decode_embedded_image_rgba(bytes, mime.context("missing image MIME type")?)
}
