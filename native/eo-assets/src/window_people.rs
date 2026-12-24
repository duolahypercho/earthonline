//! (`--room-people`) The figures seen in the rooms behind windows: small pictures of the engine's
//! own street people, each from every 30 degrees, with their normals, depth and dye mask.
//!
//! `scripts/assets/window-people/render.py` renders them and writes the manifest; the pictures live
//! in `external/window-people/` (git-ignored, not filled by `scripts/setup-assets.py`). Here they
//! are checked against the manifest, brought to the size of the room atlas and packed for the GPU,
//! once, into `native/cache/rooms/window-people-v1.bin`. Without the folder there are no figures.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use crate::interiors::{build_color_quad_mips, build_nrd_quad_mips, decode_png_rgba, expected_mip_bytes, write_cache_atomic};

/// Written by the script with the pictures; the cells, the frames and every file's SHA-256.
pub const MANIFEST_JSON: &str = include_str!("../../assets/window-people-manifest.json");
/// The folder the pictures are read from.
pub const SET: eo_data::external::Set = eo_data::external::Set { env: "EO_WINDOW_PEOPLE_ROOT", dir: "window-people" };
pub const SCHEMA: &str = "earthonline-window-people-v1";
/// A layer holds this many cells across and down.
pub const CELLS: [u32; 2] = [4, 2];
/// Bump when the cooked layout, its filter or its encoding changes.
const COOK_VERSION: u32 = 1;
const CACHE_MAGIC: &[u8; 8] = b"EOWP0001";

/// One person in one pose, or walking.
#[derive(Clone, Debug, Deserialize)]
pub struct Figure {
    pub id: String,
    /// The seat drawn with the figure ("" for none).
    pub sits: String,
    /// The first cell; a figure's cells follow it, phase by phase, the views within a phase.
    pub first: u32,
    pub views: u32,
    pub phases: u32,
    /// Metres across a cell (a cell is twice as tall, its foot on the floor).
    pub frame_w: f32,
    /// Metres from the floor to the crown as posed, and standing at rest.
    pub height: f32,
    pub stature: f32,
    /// A walker's metres per cycle.
    #[serde(default)]
    pub stride: f32,
    /// A walker's seconds per cycle.
    #[serde(default)]
    pub cycle_s: f32,
    /// The street person drawn (`native/assets/people-manifest.json`).
    pub avatar: String,
}

#[derive(Clone, Debug, Deserialize)]
struct File {
    path: String,
    bytes: u64,
    sha256: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    pub schema: String,
    /// The pictures' cell and layer sides, pixels.
    pub cell: [u32; 2],
    pub layer: u32,
    pub layers: u32,
    /// Metres of depth, toward the eye and away, that the depth channel spans.
    pub depth_span: f32,
    pub figures: Vec<Figure>,
    files: Vec<File>,
}

impl Manifest {
    pub fn parse(json: &str) -> Result<Manifest> {
        let m: Manifest = serde_json::from_str(json).context("window people: manifest")?;
        if m.schema != SCHEMA {
            bail!("window people: schema {:?}, not {SCHEMA:?}", m.schema);
        }
        if m.figures.is_empty() {
            return Ok(m); // (the pictures are not made yet: no figures)
        }
        if m.cell.map(|c| c.is_power_of_two()) != [true; 2] || m.cell[1] != 2 * m.cell[0] || [m.cell[0] * CELLS[0], m.cell[1] * CELLS[1]] != [m.layer; 2] {
            bail!("window people: {:?} px cells do not fill a {} px layer {CELLS:?}", m.cell, m.layer);
        }
        if m.files.len() != 2 * m.layers as usize {
            bail!("window people: {} files for {} layers", m.files.len(), m.layers);
        }
        let cells = m.layers * CELLS[0] * CELLS[1];
        for f in &m.figures {
            if f.views == 0 || f.phases == 0 || f.first + f.views * f.phases > cells || f.frame_w <= 0.0 || f.stature <= 0.0 {
                bail!("window people: {} lies outside the {cells} cells", f.id);
            }
        }
        Ok(m)
    }

    fn file(&self, name: &str) -> Result<&File> {
        self.files.iter().find(|f| f.path == name).with_context(|| format!("window people: no {name} in the manifest"))
    }
}

/// The checked-in manifest (no figures until the script has made them).
pub fn manifest() -> &'static Manifest {
    static MAN: LazyLock<Manifest> = LazyLock::new(|| Manifest::parse(MANIFEST_JSON).expect("native/assets/window-people-manifest.json"));
    &MAN
}

/// The figures packed as layers of the room atlas: `[layer][mip]` bytes.
pub struct Sheet {
    pub color_layers: Vec<Vec<Vec<u8>>>,
    pub nrd_layers: Vec<Vec<Vec<u8>>>,
    pub from_cache: bool,
    pub ms: f64,
}

/// One layer's mips from its two pictures. Every cell is filtered on its own, as two squares one
/// over the other, so a figure never bleeds into the next.
fn cook_layer(man: &Manifest, color: &[u8], nrd: &[u8], res: u32, mips: u32, bc7: bool) -> [Vec<Vec<u8>>; 2] {
    let (side, q) = (man.layer as usize, man.cell[0] as usize);
    let skip = (man.layer / res).ilog2() as usize; // the pictures are finer than the atlas
    let levels = mips as usize + skip;
    let mut out = [0, 1].map(|_| (0..mips).map(|m| vec![0u8; ((res >> m) as usize).pow(2) * 4]).collect::<Vec<_>>());
    let square = |src: &[u8], x: usize, y: usize| -> Vec<u8> { (0..q).flat_map(|r| src[((y + r) * side + x) * 4..][..q * 4].to_vec()).collect() };
    for cy in 0..2 * CELLS[1] as usize {
        for cx in 0..CELLS[0] as usize {
            let (c, alpha) = build_color_quad_mips(&square(color, cx * q, cy * q), q, levels, true);
            let n = build_nrd_quad_mips(&square(nrd, cx * q, cy * q), q, levels, Some(&alpha));
            for (dst, chain) in out.iter_mut().zip([c, n]) {
                for (m, layer) in dst.iter_mut().enumerate() {
                    let (w, full) = (q >> (m + skip), (res >> m) as usize);
                    for r in 0..w {
                        layer[((cy * w + r) * full + cx * w) * 4..][..w * 4].copy_from_slice(&chain[m + skip][r * w * 4..][..w * 4]);
                    }
                }
            }
        }
    }
    if bc7 {
        for chain in &mut out {
            for (m, layer) in chain.iter_mut().enumerate() {
                *layer = crate::bc::bc7_rgba(layer, res >> m, res >> m);
            }
        }
    }
    out
}

fn read_layer(root: &Path, man: &Manifest, name: &str) -> Result<Vec<u8>> {
    let f = man.file(name)?;
    let path = root.join(name);
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() as u64 != f.bytes || !crate::glb::sha256_hex(&bytes).eq_ignore_ascii_case(&f.sha256) {
        bail!("{} is not the file the manifest names; refused", path.display());
    }
    let (w, h, rgba) = decode_png_rgba(&bytes)?;
    if [w, h] != [man.layer as usize; 2] {
        bail!("{}: {w}x{h}, not {}", path.display(), man.layer);
    }
    Ok(rgba)
}

fn cache_key(json: &str, res: u32, mips: u32, bc7: bool) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(json.as_bytes());
    for v in [COOK_VERSION, res, mips, u32::from(bc7)] {
        h.update(v.to_le_bytes());
    }
    h.finalize().into()
}

fn encode(sheet: &Sheet, key: &[u8; 32]) -> Vec<u8> {
    let mut out = [CACHE_MAGIC.as_slice(), key].concat();
    for mip in sheet.color_layers.iter().chain(&sheet.nrd_layers).flatten() {
        out.extend_from_slice(mip);
    }
    let sum = Sha256::digest(&out);
    out.extend_from_slice(&sum);
    out
}

fn decode(bytes: &[u8], key: &[u8; 32], layers: u32, res: u32, mips: u32, bc7: bool) -> Option<Sheet> {
    let (body, sum) = bytes.split_at_checked(bytes.len().checked_sub(32)?)?;
    let mut rest = body.strip_prefix(CACHE_MAGIC)?.strip_prefix(key)?;
    if Sha256::digest(body).as_slice() != sum {
        return None;
    }
    let mut bank = || -> Option<Vec<Vec<Vec<u8>>>> {
        (0..layers)
            .map(|_| {
                (0..mips)
                    .map(|m| {
                        let (mip, tail) = rest.split_at_checked(expected_mip_bytes(res, m, bc7))?;
                        rest = tail;
                        Some(mip.to_vec())
                    })
                    .collect()
            })
            .collect()
    };
    let (color_layers, nrd_layers) = (bank()?, bank()?);
    rest.is_empty().then_some(Sheet { color_layers, nrd_layers, from_cache: true, ms: 0.0 })
}

/// The figures as layers of an atlas of `res` px and `mips` levels: from the cache, else cooked
/// from the pictures and kept. None without figures or without their folder; an error when a
/// picture is not the one the manifest names.
pub fn load_cached(cache_dir: Option<&Path>, res: u32, mips: u32, bc7: bool) -> Result<Option<Sheet>> {
    let man = manifest();
    if man.figures.is_empty() {
        return Ok(None);
    }
    let t = std::time::Instant::now();
    if !res.is_power_of_two() || res > man.layer || (res / CELLS[0]) >> (mips.max(1) - 1) == 0 {
        bail!("window people: a {res} px atlas of {mips} mips cannot hold {:?} px cells", man.cell);
    }
    let key = cache_key(MANIFEST_JSON, res, mips, bc7);
    let kept: Option<PathBuf> = cache_dir.map(|d| d.join("rooms").join(if bc7 { "window-people-v1.bin" } else { "window-people-v1-rgba8.bin" }));
    if let Some(sheet) = kept.as_ref().and_then(|p| std::fs::read(p).ok()).and_then(|b| decode(&b, &key, man.layers, res, mips, bc7)) {
        return Ok(Some(Sheet { ms: t.elapsed().as_secs_f64() * 1e3, ..sheet }));
    }
    let Some(root) = SET.root().filter(|r| r.is_dir()) else {
        return Ok(None);
    };
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(man.layers as usize);
    let next = std::sync::atomic::AtomicU32::new(0);
    let cooked = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| -> Result<Vec<(u32, [Vec<Vec<u8>>; 2])>> {
                    let mut mine = vec![];
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= man.layers {
                            return Ok(mine);
                        }
                        let [color, nrd] = ["color", "nrd"].map(|kind| read_layer(&root, man, &format!("{kind}/{i:02}.png")));
                        mine.push((i, cook_layer(man, &color?, &nrd?, res, mips, bc7)));
                    }
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().expect("window people: cook")).collect::<Result<Vec<_>>>()
    })?;
    let mut layers: Vec<_> = cooked.into_iter().flatten().collect();
    layers.sort_by_key(|(i, _)| *i);
    let (color_layers, nrd_layers) = layers.into_iter().map(|(_, [c, n])| (c, n)).unzip();
    let sheet = Sheet { color_layers, nrd_layers, from_cache: false, ms: t.elapsed().as_secs_f64() * 1e3 };
    if let Some(p) = kept {
        write_cache_atomic(&p, &encode(&sheet, &key));
    }
    Ok(Some(sheet))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> Manifest {
        let file = |p: &str| format!(r#"{{"path":"{p}","bytes":1,"sha256":"00"}}"#);
        Manifest::parse(&format!(
            r#"{{"schema":"{SCHEMA}","cell":[32,64],"layer":128,"layers":1,"depth_span":1.2,
               "figures":[{{"id":"a","sits":"","first":0,"views":8,"phases":1,"frame_w":1.0,"height":1.7,"stature":1.7,"avatar":"b"}}],
               "files":[{},{}]}}"#,
            file("color/00.png"),
            file("nrd/00.png")
        ))
        .unwrap()
    }

    #[test]
    fn the_checked_in_manifest_is_whole() {
        let m = manifest();
        let ids: std::collections::HashSet<_> = m.figures.iter().map(|f| &f.id).collect();
        assert_eq!(ids.len(), m.figures.len(), "each figure once");
        for i in 0..m.layers {
            for kind in ["color", "nrd"] {
                assert_eq!(m.file(&format!("{kind}/{i:02}.png")).unwrap().sha256.len(), 64);
            }
        }
        assert!(Manifest::parse(&MANIFEST_JSON.replace(SCHEMA, "other")).is_err());
    }

    /// Each cell's mips hold that cell's figure alone, down to the last, at half the pictures' size.
    #[test]
    fn a_cell_never_bleeds_into_the_next() {
        let m = small();
        let side = m.layer as usize;
        let (mut color, mut nrd) = (vec![0u8; side * side * 4], vec![0u8; side * side * 4]);
        let shade = |cx: usize, cy: usize| (20 + 25 * (cy * 4 + cx)) as u8;
        for y in 0..side {
            for x in 0..side {
                let v = shade(x / 32, y / 64);
                color[(y * side + x) * 4..][..4].copy_from_slice(&[v, v, v, 255]);
                nrd[(y * side + x) * 4..][..4].copy_from_slice(&[128, 128, v, v]);
            }
        }
        let [c, n] = cook_layer(&m, &color, &nrd, 64, 4, false);
        for mip in 0..4 {
            let full = 64usize >> mip;
            assert_eq!([c[mip].len(), n[mip].len()], [full * full * 4; 2]);
            for y in 0..full {
                for x in 0..full {
                    let want = shade(x * 4 / full, y * 2 / full) as i32;
                    for got in [c[mip][(y * full + x) * 4], n[mip][(y * full + x) * 4 + 2], n[mip][(y * full + x) * 4 + 3]] {
                        assert!((got as i32 - want).abs() <= 1, "mip {mip} at {x},{y}: {got} for {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_cache_gives_back_what_was_cooked_and_nothing_else() {
        let layer = |v: u8| (0..3).map(|m| vec![v; expected_mip_bytes(16, m, false)]).collect::<Vec<_>>();
        let sheet = Sheet { color_layers: vec![layer(1), layer(2)], nrd_layers: vec![layer(3), layer(4)], from_cache: false, ms: 0.0 };
        let key = cache_key("m", 16, 3, false);
        let mut bytes = encode(&sheet, &key);
        let back = decode(&bytes, &key, 2, 16, 3, false).unwrap();
        assert!(back.from_cache && back.color_layers == sheet.color_layers && back.nrd_layers == sheet.nrd_layers);
        assert!(decode(&bytes, &cache_key("m", 16, 3, true), 2, 16, 3, false).is_none(), "another key");
        assert!(decode(&bytes, &key, 3, 16, 3, false).is_none(), "another size");
        bytes[60] ^= 1;
        assert!(decode(&bytes, &key, 2, 16, 3, false).is_none(), "a damaged file");
    }
}
