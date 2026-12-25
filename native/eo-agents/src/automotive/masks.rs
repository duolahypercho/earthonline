//! Each fleet body's baked wear masks (Docs/CAR-MATERIALS-PLAN.md, step CM8).
//!
//! `scripts/assets/enhance-vehicles/build_masks.py` bakes, for each body of a masked set
//! (`MASKED_SETS`), `<set>/<body>-lod0.masks.png`, a 4096 x 4096 8-bit RGBA PNG (R ambient
//! occlusion, 1 open; G cavity, 1 in a crease; B edge wear, 1 on a convex edge; A dirt,
//! 1 heavy; all linear, rows top to bottom), and `<set>/<body>-lod0.mask-uv.bin`, the atlas
//! coordinate of every triangle corner of the body's finest GLB (a 48-byte header:
//! `EOMASKUV`, u32 version 1, u32 corner count, the GLB's SHA-256; then one unorm16 (u, v)
//! pair per corner, glTF convention, in the order of the default scene's mesh nodes by node
//! index, each mesh's primitives in order, each primitive's indices in order).
//!
//! The masks are not in the repository: they live in the folder `EO_VEHICLE_MASKS_ROOT`
//! names, else `external/vehicle-masks/` (`eo_data::external::VEHICLE_MASKS`), filled from
//! the asset store by `build_masks.py --fetch`. `data/vehicle-masks.json` pins them by the
//! GLB's URL (bytes and SHA-256 per file).
//!
//! The GLB itself is unchanged and no shader reads the masks yet. Registration refuses a
//! masked body whose masks are not listed for its very GLB, or are present but wrong (a
//! stale digest, another body's files, the wrong size, coordinates that do not give each
//! corner a place). A body whose masks are not fetched is drawn without them, with a note:
//! a checkout with nothing fetched draws every car.
use crate::catalog::Lod;
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

/// An imported car's masks, cage, frames and tyres, by its GLB's SHA-256.
#[path = "kit.rs"]
pub mod kit;

pub const VEHICLE_MASKS: &str = include_str!("../../data/vehicle-masks.json");

/// The body folders whose bodies must carry masks (the plan's fleet-v4 and studio
/// cars). fleet-v3's bodies carry none.
pub const MASKED_SETS: [&str; 3] = ["/assets/vehicles/fleet-v4/", "/assets/vehicles/studio-cars/", "/assets/vehicles/patrol-sedan/"];

/// The masks' width and height (AGENTS.md: vehicle maps at 4096 x 4096).
pub const MASK_SIZE: u32 = 4096;

const UV_MAGIC: &[u8; 8] = b"EOMASKUV";
const UV_VERSION: u32 = 1;
const UV_HEADER: usize = 48;

/// A triangle that, at the body's mean texel density, would cover at least `MIN_TEXELS` and be
/// at least `MIN_WIDTH_TEXELS` wide at its narrowest must keep area in the atlas. A thinner
/// sliver may fall on a line of the unorm16 grid (16 steps a texel), where its corners still
/// sample along its length. bake_masks.py's MIN_TEXELS and MIN_WIDTH_TEXELS.
const MIN_TEXELS: f64 = 0.25;
const MIN_WIDTH_TEXELS: f64 = 0.25;
/// The share of the atlas the body's triangles must cover (the shipped bodies cover about 0.3).
const MIN_ATLAS_SHARE: f64 = 0.05;

/// The masks' folder this run: the folder `EO_VEHICLE_MASKS_ROOT` names, else
/// `<repo_root>/external/vehicle-masks`; None under `--no-external` without the variable.
pub fn root(repo_root: &Path) -> Option<PathBuf> {
    let set = eo_data::external::VEHICLE_MASKS;
    let repo = eo_data::external::default_enabled().then_some(repo_root);
    set.resolve(std::env::var_os(set.env), repo)
}

#[derive(Clone, Debug, Deserialize)]
pub struct MaskFile {
    /// Under the masks' folder: `<set>/<file>`.
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

impl MaskFile {
    fn asset(&self) -> eo_assets::AssetRef {
        eo_assets::AssetRef { url: self.path.clone(), sha256: self.sha256.clone(), bytes: self.bytes, storey: None }
    }

    /// The file under the masks' folder `root` (None for a path that would leave it).
    pub fn at(&self, root: &Path) -> Option<PathBuf> {
        let p = Path::new(&self.path);
        p.components().all(|c| matches!(c, Component::Normal(_))).then(|| root.join(p))
    }

    /// The file's bytes under the masks' folder `root`, verified against its pin.
    pub fn read(&self, root: &Path) -> Result<Vec<u8>> {
        let p = self.at(root).with_context(|| format!("{} leaves the masks' folder", self.path))?;
        eo_assets::glb::read_verified(&p, &self.asset())
    }
}

/// One body's masks (`data/vehicle-masks.json`, by the URL of its finest GLB).
#[derive(Clone, Debug, Deserialize)]
pub struct BodyMasks {
    /// The SHA-256 of the GLB the masks were baked from.
    pub glb_sha256: String,
    pub maps: MaskFile,
    pub uv: MaskFile,
    pub corners: u64,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Masks {
    pub bodies: BTreeMap<String, BodyMasks>,
}

/// What registration found for a body's masks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MaskState {
    /// The body is outside the masked sets.
    NotRequired,
    /// Both files are here and correct.
    Present,
    /// Neither file is here: the body is drawn without masks.
    NotFetched,
}

impl Masks {
    pub fn compiled() -> Result<Self> {
        serde_json::from_str(VEHICLE_MASKS).context("eo-agents/data/vehicle-masks.json")
    }

    /// Whether a body whose finest GLB is at `lod0_url` must carry masks.
    pub fn required(lod0_url: &str) -> bool {
        MASKED_SETS.iter().any(|set| lod0_url.starts_with(set))
    }

    /// The mask files the list names for a body (none when it names none).
    pub fn files(&self, lod0_url: &str) -> Vec<&MaskFile> {
        self.bodies.get(lod0_url).map(|m| vec![&m.maps, &m.uv]).unwrap_or_default()
    }

    /// Registration of a body's masks, from its finest level of detail, with the masks'
    /// folder `root` (None: no folder this run). A body outside the masked sets passes. One
    /// inside them is refused unless the list names masks for this very GLB; when neither
    /// file is in `root` it is `NotFetched` (drawn without masks); when either is, both must
    /// verify, the maps be 4096 x 4096 RGBA at 8 bits, and the coordinates give each corner
    /// of the GLB a place, with no triangle of a quarter texel or more collapsed to no area.
    pub fn verify(&self, root: Option<&Path>, repo_root: &Path, lod0: &Lod) -> Result<MaskState> {
        if !Self::required(&lod0.url) {
            return Ok(MaskState::NotRequired);
        }
        let blocked = |why: String| -> anyhow::Error {
            anyhow::anyhow!("Vehicle registration blocked. {} {why} (bake them with scripts/assets/enhance-vehicles/build_masks.py)", lod0.url)
        };
        let Some(m) = self.bodies.get(&lod0.url) else {
            return Err(blocked("has no baked masks".into()));
        };
        if !m.glb_sha256.eq_ignore_ascii_case(&lod0.sha256) {
            return Err(blocked(format!("has masks baked from another build ({})", m.glb_sha256)));
        }
        if let Some(f) = [&m.maps, &m.uv].into_iter().find(|f| f.at(Path::new("")).is_none()) {
            return Err(blocked(format!("masks: {} leaves the masks' folder", f.path)));
        }
        let Some(root) = root else {
            return Ok(MaskState::NotFetched);
        };
        let here = [&m.maps, &m.uv].map(|f| f.at(root).is_some_and(|p| p.exists()));
        match here {
            [false, false] => return Ok(MaskState::NotFetched),
            [true, true] => {}
            _ => {
                return Err(blocked(format!(
                    "masks: only one of {} and {} is in {} (fetch them again with build_masks.py --fetch)",
                    m.maps.path,
                    m.uv.path,
                    root.display()
                )));
            }
        }
        let png = m.maps.read(root).map_err(|e| blocked(format!("masks: {e:#}")))?;
        let info = png::Decoder::new(std::io::Cursor::new(&png[..]))
            .read_info()
            .map_err(|e| blocked(format!("masks: {} is not a PNG: {e}", m.maps.path)))?;
        let info = info.info();
        if (info.width, info.height) != (MASK_SIZE, MASK_SIZE)
            || info.color_type != png::ColorType::Rgba
            || info.bit_depth != png::BitDepth::Eight
        {
            return Err(blocked(format!(
                "masks: {} is {}x{} {:?} {:?}, not {MASK_SIZE}x{MASK_SIZE} RGBA at 8 bits",
                m.maps.path, info.width, info.height, info.color_type, info.bit_depth
            )));
        }
        let uv = m.uv.read(root).map_err(|e| blocked(format!("masks: {e:#}")))?;
        let glb = crate::catalog::read_verified(repo_root, &lod0.asset())?;
        check_corners(&uv, &glb, &lod0.sha256, m.corners).map_err(|e| blocked(format!("masks: {} {e:#}", m.uv.path)))?;
        Ok(MaskState::Present)
    }
}

/// The note a body drawn without its masks leaves (`library::Meta::vehicle_notes`).
pub fn not_fetched_note(lod0_url: &str, root: Option<&Path>) -> String {
    let at = root.map_or_else(|| "no masks' folder this run".to_string(), |r| r.display().to_string());
    format!("masks not fetched: {lod0_url} is drawn without them ({at}; scripts/assets/enhance-vehicles/build_masks.py --fetch gets them)")
}

/// (`--car-wear`) Each mesh primitive's first corner in the coordinate file (`corners`'
/// order: the default scene's mesh nodes by node index, each mesh's primitives in order),
/// by (node index, primitive index). None when a node is reached twice, as its corners
/// would then have two places, or a primitive has no positions.
pub fn corner_bases(doc: &gltf::Document) -> Option<BTreeMap<(usize, usize), u32>> {
    let scene = doc.default_scene().or_else(|| doc.scenes().next())?;
    let mut nodes = vec![];
    let mut stack: Vec<_> = scene.nodes().collect();
    while let Some(n) = stack.pop() {
        stack.extend(n.children());
        nodes.push(n);
    }
    nodes.sort_by_key(|n| n.index());
    let mut out = BTreeMap::new();
    let mut at = 0u32;
    for (i, node) in nodes.iter().enumerate() {
        if i > 0 && nodes[i - 1].index() == node.index() {
            return None;
        }
        let Some(mesh) = node.mesh() else { continue };
        for p in mesh.primitives() {
            out.insert((node.index(), p.index()), at);
            let count = match p.indices() {
                Some(a) => a.count(),
                None => p.get(&gltf::Semantic::Positions)?.count(),
            };
            at += u32::try_from(count).ok()?;
        }
    }
    Some(out)
}

/// The coordinate file's corners as read: one unorm16 (u, v) pair a corner, u in the low
/// half (glTF convention, v 0 at the top row), after checking the header's magic, version
/// and count.
pub fn read_corners(uv: &[u8]) -> Result<Vec<u32>> {
    ensure!(uv.len() >= UV_HEADER && &uv[..8] == UV_MAGIC, "is not a mask coordinate file");
    let version = u32::from_le_bytes(uv[8..12].try_into()?);
    let count = u32::from_le_bytes(uv[12..16].try_into()?) as usize;
    ensure!(version == UV_VERSION, "is version {version}, not {UV_VERSION}");
    ensure!(uv.len() == UV_HEADER + count * 4, "holds {} bytes for {count} corners", uv.len());
    Ok(uv[UV_HEADER..].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// The corners of a GLB's drawn triangles, in the masks' order, each at its
/// position in its node's frame.
fn corners(glb: &[u8]) -> Result<Vec<[f32; 3]>> {
    let gltf = eo_assets::material_extensions::parse_glb(glb).map_err(|e| anyhow::anyhow!("glTF parse: {e}"))?;
    let blob = gltf.blob.as_deref().unwrap_or_default();
    let doc = &gltf.document;
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("no scene")?;
    let mut nodes = vec![];
    let mut stack: Vec<_> = scene.nodes().collect();
    while let Some(n) = stack.pop() {
        stack.extend(n.children());
        nodes.push(n);
    }
    nodes.sort_by_key(|n| n.index());
    let mut out = vec![];
    for node in nodes {
        let Some(mesh) = node.mesh() else { continue };
        for p in mesh.primitives() {
            ensure!(p.mode() == gltf::mesh::Mode::Triangles, "primitive mode {:?} (triangles only)", p.mode());
            let reader = p.reader(|b| match b.source() {
                gltf::buffer::Source::Bin => Some(blob),
                gltf::buffer::Source::Uri(_) => None,
            });
            let pos: Vec<[f32; 3]> = reader.read_positions().context("primitive without POSITION")?.collect();
            match reader.read_indices() {
                Some(ix) => {
                    for i in ix.into_u32() {
                        out.push(*pos.get(i as usize).context("index out of range")?);
                    }
                }
                None => out.extend_from_slice(&pos),
            }
        }
    }
    Ok(out)
}

/// The masks' image itself: 4096 x 4096 RGBA at 8 bits.
pub(crate) fn check_maps(png: &[u8]) -> Result<()> {
    let reader = png::Decoder::new(std::io::Cursor::new(png)).read_info().map_err(|e| anyhow::anyhow!("the masks are not a PNG: {e}"))?;
    let i = reader.info();
    ensure!(
        (i.width, i.height) == (MASK_SIZE, MASK_SIZE) && i.color_type == png::ColorType::Rgba && i.bit_depth == png::BitDepth::Eight,
        "the masks are {}x{} {:?} {:?}, not {MASK_SIZE}x{MASK_SIZE} RGBA at 8 bits",
        i.width,
        i.height,
        i.color_type,
        i.bit_depth
    );
    Ok(())
}

pub(crate) fn check_corners(uv: &[u8], glb: &[u8], glb_sha256: &str, listed: u64) -> Result<()> {
    ensure!(uv.len() >= UV_HEADER && &uv[..8] == UV_MAGIC, "is not a mask coordinate file");
    let version = u32::from_le_bytes(uv[8..12].try_into()?);
    let count = u32::from_le_bytes(uv[12..16].try_into()?) as usize;
    ensure!(version == UV_VERSION, "is version {version}, not {UV_VERSION}");
    let sha: String = uv[16..48].iter().map(|b| format!("{b:02x}")).collect();
    ensure!(sha.eq_ignore_ascii_case(glb_sha256), "belongs to GLB {sha}");
    ensure!(uv.len() == UV_HEADER + count * 4, "holds {} bytes for {count} corners", uv.len());
    ensure!(count as u64 == listed, "holds {count} corners, the manifest {listed}");
    let at = corners(glb)?;
    ensure!(at.len() == count, "holds {count} corners; the GLB draws {}", at.len());
    let coord = |i: usize| -> [i64; 2] {
        let o = UV_HEADER + i * 4;
        [u16::from_le_bytes([uv[o], uv[o + 1]]) as i64, u16::from_le_bytes([uv[o + 2], uv[o + 3]]) as i64]
    };
    // Each triangle's area (m²) and narrowest width (m) in its node's frame, and its area in the atlas (texels).
    let texel = (MASK_SIZE as f64 / 65535.0).powi(2);
    let n = count / 3;
    let (mut area, mut width, mut atlas) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    for t in 0..n {
        let [a, b, c] = [0, 1, 2].map(|k| glam::DVec3::from(at[3 * t + k].map(f64::from)));
        area[t] = 0.5 * (b - a).cross(c - a).length();
        let longest = (b - a).length().max((c - b).length()).max((a - c).length());
        width[t] = if longest > 0.0 { 2.0 * area[t] / longest } else { 0.0 };
        let [p, q, r] = [0, 1, 2].map(|k| coord(3 * t + k));
        atlas[t] = 0.5 * ((q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1])).abs() as f64 * texel;
    }
    let (area_sum, atlas_sum): (f64, f64) = (area.iter().sum(), atlas.iter().sum());
    let share = atlas_sum / (MASK_SIZE as f64).powi(2);
    ensure!(share >= MIN_ATLAS_SHARE, "covers {:.3} of the atlas, under {MIN_ATLAS_SHARE}", share);
    let density = (atlas_sum / area_sum.max(f64::MIN_POSITIVE)).sqrt(); // texels per metre
    let collapsed = (0..n)
        .filter(|&t| atlas[t] == 0.0 && area[t] * density * density >= MIN_TEXELS && width[t] * density >= MIN_WIDTH_TEXELS)
        .count();
    if collapsed > 0 {
        bail!("collapses {collapsed} triangles of at least {MIN_TEXELS} texels and {MIN_WIDTH_TEXELS} texels wide to no area in the atlas");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::AgentsJs;

    fn repo() -> PathBuf {
        eo_data::DataPaths::discover().unwrap().repo_root
    }

    /// Every masked body of the fleet as the play look draws it (fleet-v4 with
    /// the studio cars over it) and as `--no-studio-cars` draws it.
    fn masked_lods() -> Vec<(String, Lod)> {
        let mut out = vec![];
        let v4 = AgentsJs::load_fleet(true).unwrap();
        let mut studio = AgentsJs::load_fleet(true).unwrap();
        studio.apply_studio_cars().unwrap();
        let mut patrol = AgentsJs::load_fleet(true).unwrap();
        patrol.apply_sf_patrol_sedan().unwrap();
        for js in [&v4, &studio, &patrol] {
            for (id, b) in &js.vehicles {
                if Masks::required(&b.lods[0].url) && !out.iter().any(|(_, l): &(String, Lod)| l.url == b.lods[0].url) {
                    out.push((id.clone(), b.lods[0].clone()));
                }
            }
        }
        out
    }

    /// This checkout's masks' folder when it holds every listed file; else None, and a line
    /// (a checkout with nothing fetched is a valid state: those checks are skipped).
    fn fetched() -> Option<PathBuf> {
        let r = root(&repo())?;
        let masks = Masks::compiled().unwrap();
        if masks.bodies.values().all(|m| [&m.maps, &m.uv].iter().all(|f| f.at(&r).is_some_and(|p| p.is_file()))) {
            Some(r)
        } else {
            eprintln!("vehicle masks are not fetched into {}; skipped", r.display());
            None
        }
    }

    /// A scratch masks' folder, removed when dropped.
    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn scratch(tag: &str) -> Scratch {
        let p = std::env::temp_dir().join(format!("eo-agents-cm8-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p)
    }
    /// Copy `src` (under `from`) to where `dst` sits under `to`.
    fn place(from: &Path, src: &MaskFile, to: &Path, dst: &MaskFile) {
        let d = dst.at(to).unwrap();
        std::fs::create_dir_all(d.parent().unwrap()).unwrap();
        std::fs::copy(src.at(from).unwrap(), d).unwrap();
    }

    #[test]
    fn automotive_registration_masks_list_every_masked_body() {
        let masks = Masks::compiled().unwrap();
        let lods = masked_lods();
        assert_eq!(lods.len(), 16, "ten fleet-v4 bodies and five studio cars, and the new patrol sedan");
        // The list pins exactly these bodies, each for its shipped GLB, inside the masks' folder.
        let mut want: Vec<&str> = lods.iter().map(|(_, l)| l.url.as_str()).collect();
        want.sort();
        assert_eq!(masks.bodies.keys().map(String::as_str).collect::<Vec<_>>(), want);
        for (id, lod) in &lods {
            let m = &masks.bodies[&lod.url];
            assert_eq!(m.glb_sha256, lod.sha256, "{id}: masks of another build");
            let set = lod.url.trim_start_matches("/assets/vehicles/").split('/').next().unwrap();
            for f in [&m.maps, &m.uv] {
                assert!(f.path.starts_with(&format!("{set}/")) && f.at(Path::new("")).is_some(), "{id}: {}", f.path);
                assert!(f.bytes > 0 && f.sha256.len() == 64, "{id}: {}", f.path);
            }
        }
    }

    #[test]
    fn automotive_registration_masks_cover_every_masked_body() {
        let Some(r) = fetched() else { return };
        let (repo, masks) = (repo(), Masks::compiled().unwrap());
        for (id, lod) in &masked_lods() {
            let state = masks.verify(Some(&r), &repo, lod).unwrap_or_else(|e| panic!("{id}: {e:#}"));
            assert_eq!(state, MaskState::Present, "{id}");
        }
    }

    #[test]
    fn automotive_registration_masks_not_fetched_still_draw() {
        let (repo, masks) = (repo(), Masks::compiled().unwrap());
        let js = AgentsJs::load_fleet(true).unwrap();
        let sedan = js.vehicles["sedan"].lods[0].clone();
        let empty = scratch("empty");
        // No masks' folder, or an empty one: drawn without masks.
        assert_eq!(masks.verify(None, &repo, &sedan).unwrap(), MaskState::NotFetched);
        assert_eq!(masks.verify(Some(&empty.0), &repo, &sedan).unwrap(), MaskState::NotFetched);
        assert!(not_fetched_note(&sedan.url, Some(&empty.0)).starts_with("masks not fetched: /assets/vehicles/fleet-v4/sedan-lod0.glb"));
        // Not listed at all, or listed for another build of the GLB: refused even with nothing fetched.
        let error = Masks::default().verify(Some(&empty.0), &repo, &sedan).unwrap_err().to_string();
        assert!(error.contains("Vehicle registration blocked") && error.contains("no baked masks"), "{error}");
        let mut other = masks.clone();
        other.bodies.get_mut(&sedan.url).unwrap().glb_sha256 = "0".repeat(64);
        assert!(other.verify(Some(&empty.0), &repo, &sedan).unwrap_err().to_string().contains("another build"));
        // A listed path that would leave the masks' folder: refused.
        let mut out = masks.clone();
        out.bodies.get_mut(&sedan.url).unwrap().uv.path = "../sedan-lod0.mask-uv.bin".into();
        assert!(out.verify(Some(&empty.0), &repo, &sedan).unwrap_err().to_string().contains("leaves"));
        // fleet-v3's bodies carry none and pass without.
        let bus = AgentsJs::load().unwrap().vehicles["cityBus"].lods[0].clone();
        assert!(!Masks::required(&bus.url));
        assert_eq!(Masks::default().verify(Some(&empty.0), &repo, &bus).unwrap(), MaskState::NotRequired);
    }

    #[test]
    fn automotive_registration_masks_refuse_wrong_ones() {
        let Some(r) = fetched() else { return };
        let (repo, masks) = (repo(), Masks::compiled().unwrap());
        let js = AgentsJs::load_fleet(true).unwrap();
        let sedan = js.vehicles["sedan"].lods[0].clone();
        let coupe = js.vehicles["coupe"].lods[0].clone();
        let (mine, theirs) = (&masks.bodies[&sedan.url], &masks.bodies[&coupe.url]);
        let refused = |m: &Masks, root: &Path| m.verify(Some(root), &repo, &sedan).unwrap_err().to_string();
        // Only one of the two files: refused.
        let half = scratch("half");
        place(&r, &mine.maps, &half.0, &mine.maps);
        assert!(refused(&masks, &half.0).contains("only one"));
        // Both, and right: present.
        place(&r, &mine.uv, &half.0, &mine.uv);
        assert_eq!(masks.verify(Some(&half.0), &repo, &sedan).unwrap(), MaskState::Present);
        // A stale digest in the list: refused.
        let mut stale = masks.clone();
        stale.bodies.get_mut(&sedan.url).unwrap().maps.sha256 = "0".repeat(64);
        assert!(refused(&stale, &half.0).contains("SHA-256"));
        // Another body's files under this body's names: refused.
        let swapped = scratch("swapped");
        place(&r, &theirs.maps, &swapped.0, &mine.maps);
        place(&r, &theirs.uv, &swapped.0, &mine.uv);
        assert!(refused(&masks, &swapped.0).contains("mismatch"));
        // The list naming another body's files for this one: refused by the coordinates' header.
        let mut relisted = masks.clone();
        let e = relisted.bodies.get_mut(&sedan.url).unwrap();
        (e.maps, e.uv, e.corners) = (theirs.maps.clone(), theirs.uv.clone(), theirs.corners);
        assert!(refused(&relisted, &r).contains("belongs to GLB"));
        // Maps of the wrong size, pinned as they are: refused.
        let small = scratch("small");
        let mut bytes = vec![];
        {
            let mut enc = png::Encoder::new(&mut bytes, 16, 16);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&[0u8; 16 * 16 * 4]).unwrap();
        }
        let maps = mine.maps.at(&small.0).unwrap();
        std::fs::create_dir_all(maps.parent().unwrap()).unwrap();
        std::fs::write(&maps, &bytes).unwrap();
        place(&r, &mine.uv, &small.0, &mine.uv);
        let mut sized = masks.clone();
        let e = sized.bodies.get_mut(&sedan.url).unwrap();
        (e.maps.sha256, e.maps.bytes) = (eo_assets::glb::sha256_hex(&bytes), bytes.len() as u64);
        assert!(refused(&sized, &small.0).contains("not 4096x4096"));
    }

    #[test]
    fn automotive_registration_masks_cover_each_corner_once() {
        let Some(r) = fetched() else { return };
        let (repo, masks) = (repo(), Masks::compiled().unwrap());
        let js = AgentsJs::load_fleet(true).unwrap();
        let lod = js.vehicles["sedan"].lods[0].clone();
        let m = &masks.bodies[&lod.url];
        let uv = m.uv.read(&r).unwrap();
        let glb = crate::catalog::read_verified(&repo, &lod.asset()).unwrap();
        check_corners(&uv, &glb, &lod.sha256, m.corners).unwrap();
        // One corner short, one corner over: refused.
        let mut short = uv[..uv.len() - 4].to_vec();
        short[12..16].copy_from_slice(&((m.corners - 1) as u32).to_le_bytes());
        assert!(check_corners(&short, &glb, &lod.sha256, m.corners - 1).unwrap_err().to_string().contains("the GLB draws"));
        let mut over = uv.clone();
        over.extend_from_slice(&[0; 12]);
        over[12..16].copy_from_slice(&((m.corners + 3) as u32).to_le_bytes());
        assert!(check_corners(&over, &glb, &lod.sha256, m.corners + 3).is_err());
        // The largest triangle squashed to a point in the atlas: refused.
        let mut flat = uv.clone();
        let at = corners(&glb).unwrap();
        let area = |t: usize| {
            let [a, b, c] = [0, 1, 2].map(|k| glam::Vec3::from(at[3 * t + k]));
            (b - a).cross(c - a).length()
        };
        let t = (0..at.len() / 3).max_by(|&x, &y| area(x).total_cmp(&area(y))).unwrap();
        let first = UV_HEADER + 3 * t * 4;
        let pair = flat[first..first + 4].to_vec();
        flat[first + 4..first + 8].copy_from_slice(&pair);
        flat[first + 8..first + 12].copy_from_slice(&pair);
        assert!(check_corners(&flat, &glb, &lod.sha256, m.corners).unwrap_err().to_string().contains("collapses"));
        // Every corner at one place: refused.
        let mut zero = uv.clone();
        zero[UV_HEADER..].fill(0);
        assert!(check_corners(&zero, &glb, &lod.sha256, m.corners).unwrap_err().to_string().contains("of the atlas"));
    }
}
