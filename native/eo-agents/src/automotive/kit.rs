//! An imported car's kit: its wear masks, crash cage, sticker frames and tyre measurements,
//! found by its GLB's SHA-256.
//!
//! The fleet's bodies have these listed in tracked files by the body's URL (masks.rs,
//! cages.rs, decals.rs, treads.rs). An imported car has no URL and may be private, so
//! `scripts/assets/enhance-vehicles/build_kit.py` makes the same things for it once, at
//! import, with the fleet's own bakes, in a folder outside the repository:
//! `external/vehicle-kits/<sha256>/` (or `EO_VEHICLE_KITS_ROOT`). `kit.json` there holds each
//! part in the shape the tracked lists have, so the same code reads both, and names each
//! file's bytes and SHA-256.
//!
//! Nothing is baked or measured here. A launch reads `kit.json` and, for the switches that
//! are on, the files it names. A car with no kit, or with a part left out of it, draws as it
//! did before without that part.
//!
//! A kitted car's levels of detail (`library::Meta::vehicle_lods`) and masks
//! (`Meta::vehicle_masks`) name its body `kit:<sha256>` ([`url`]), where the fleet's name a
//! GLB: `of_url` finds the kit again from it.
use crate::automotive::cages::{BodyCages, Cage};
use crate::automotive::decals::BodyFrames;
use crate::automotive::masks::{BodyMasks, MaskFile};
use crate::automotive::treads::{BodyTreads, LodTyres};
use crate::catalog::Lod;
use anyhow::{Context, Result, ensure};
use eo_data::external::Set;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const VEHICLE_KITS: Set = Set { env: "EO_VEHICLE_KITS_ROOT", dir: "vehicle-kits" };
const VERSION: u32 = 1;
const SCHEME: &str = "kit:";
/// One vertex's dent weights (`dent_stream::strongest`).
type Words = [u32; crate::automotive::dent_stream::DENT_WEIGHTS];

/// One car's kit (`kit.json`) and the folder it was read from.
#[derive(Clone, Debug, Deserialize)]
pub struct Kit {
    pub version: u32,
    pub glb_sha256: String,
    pub glb_bytes: u64,
    pub masks: Option<BodyMasks>,
    /// The finest level alone: the coarser ones are made from it as the car loads, and take
    /// their vertices' weights from it (`dent_stream::level_words`).
    pub cage: Option<BodyCages>,
    pub frames: Option<BodyFrames>,
    pub tyres: Option<BodyTreads>,
    /// Each part the script could not make, with why.
    #[serde(default)]
    pub left_out: BTreeMap<String, String>,
    #[serde(skip)]
    pub dir: PathBuf,
}

/// The kits' folder this run (None under `--no-external` without the variable).
pub fn root() -> Option<PathBuf> {
    VEHICLE_KITS.root()
}

/// The name a kitted car's body goes by in the library's lists.
pub fn url(glb_sha256: &str) -> String {
    format!("{SCHEME}{}", glb_sha256.to_ascii_lowercase())
}

/// The kit of the car whose GLB has this SHA-256: None when it has none this run; an error
/// when its folder is there and `kit.json` is not this car's.
pub fn of(glb_sha256: &str) -> Result<Option<Kit>> {
    root().map_or(Ok(None), |r| at(&r, glb_sha256))
}

/// The kit a library list's `url` names (`of`). A `--fleet-v5` body's is found by its file's
/// pinned digest; None for any other fleet body's URL.
pub fn of_url(url: &str) -> Result<Option<Kit>> {
    if let Some(sha) = url.strip_prefix(SCHEME) {
        return of(sha);
    }
    match url.contains("/fleet-v5/").then(|| crate::catalog::fleet_v5_sha256(url)).flatten() {
        Some(sha) => of(&sha),
        None => Ok(None),
    }
}

/// `of` under the kits' folder `root`.
pub fn at(root: &Path, glb_sha256: &str) -> Result<Option<Kit>> {
    let sha = glb_sha256.to_ascii_lowercase();
    ensure!(sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()), "{glb_sha256:?} is not a SHA-256");
    let dir = root.join(&sha);
    let path = dir.join("kit.json");
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read(&path).with_context(|| path.display().to_string())?;
    let mut kit: Kit = serde_json::from_slice(&text).with_context(|| path.display().to_string())?;
    ensure!(kit.version == VERSION, "{} is version {}, not {VERSION}", path.display(), kit.version);
    let named = [Some(&kit.glb_sha256), kit.masks.as_ref().map(|m| &m.glb_sha256), kit.frames.as_ref().map(|f| &f.glb_sha256), kit.tyres.as_ref().map(|t| &t.glb_sha256)];
    ensure!(named.iter().flatten().all(|s| s.eq_ignore_ascii_case(&sha)), "{} holds another car's parts", path.display());
    if let Some(c) = &kit.cage {
        ensure!(c.lods.len() == 1 && c.lods[0].glb_sha256.eq_ignore_ascii_case(&sha), "{} holds another car's cage", path.display());
    }
    if let Some(t) = &mut kit.tyres {
        // the second level is the first simplified: the same tyres, a map's level coarser
        ensure!(t.lods.len() == 1, "{} holds tyres measured on {} levels", path.display(), t.lods.len());
        let LodTyres { url, sha256, wheels } = t.lods[0].clone();
        t.lods.push(LodTyres { url, sha256, wheels });
    }
    kit.dir = dir;
    Ok(Some(kit))
}

impl Kit {
    /// The body's levels of detail for `library::Meta::vehicle_lods` (its one file).
    pub fn lods(&self) -> Vec<Lod> {
        vec![Lod { url: url(&self.glb_sha256), sha256: self.glb_sha256.clone(), bytes: self.glb_bytes }]
    }

    /// The masks' two files, when both are in the folder.
    pub fn mask_files(&self) -> Option<(&MaskFile, &MaskFile)> {
        let m = self.masks.as_ref()?;
        [&m.maps, &m.uv].iter().all(|f| f.at(&self.dir).is_some_and(|p| p.is_file())).then_some((&m.maps, &m.uv))
    }

    /// The finest level's cage, its file checked against the list (None: the kit has none).
    pub fn read_cage(&self) -> Result<Option<Cage>> {
        let Some(b) = &self.cage else { return Ok(None) };
        let f = &b.lods[0];
        let cage = Cage::parse(&f.read(&self.dir)?).with_context(|| f.path.clone())?;
        ensure!(
            cage.points.len() as u64 == b.cage_points && cage.vertices() as u64 == f.vertices && cage.rigid as u64 == f.rigid_vertices,
            "{}: not the cage kit.json lists",
            f.path
        );
        Ok(Some(cage))
    }

    /// A coarser level's dent words (`dent_stream::level_words`), kept in `cache` (the
    /// game's: `eo_assets::default_cache_dir()`) by the car and the level's own vertices.
    pub fn level_words(&self, cache: &Path, finest: &[crate::AgentVertex], words: &[Words], level: &[crate::AgentVertex]) -> Result<Vec<Words>> {
        let cage = self.cage.as_ref().context("the kit has no cage")?;
        let digest = eo_assets::glb::sha256_hex(bytemuck::cast_slice(level));
        let path = cache.join("vehicle-kits").join(format!("{}-{digest}-v1.words", cage.lods[0].sha256));
        if let Ok(b) = std::fs::read(&path) && b.len() == std::mem::size_of_val(level) / std::mem::size_of::<crate::AgentVertex>() * std::mem::size_of::<Words>() {
            return Ok(bytemuck::pod_collect_to_vec(&b));
        }
        let made = crate::automotive::dent_stream::level_words(finest, words, level)?;
        // whole or not at all; a cache that cannot be written costs the next launch the same work
        let part = path.with_extension(format!("part{}", std::process::id()));
        let _ = std::fs::create_dir_all(path.parent().expect("a folder")).and_then(|_| std::fs::write(&part, bytemuck::cast_slice::<Words, u8>(&made))).and_then(|_| std::fs::rename(&part, &path));
        Ok(made)
    }

    /// Every check registration makes of a fleet body's parts, against this car's GLB. For the
    /// import and the tests: it reads and parses the GLB again, which a launch need not.
    pub fn verify(&self, glb: &[u8]) -> Result<()> {
        ensure!(eo_assets::glb::sha256_hex(glb).eq_ignore_ascii_case(&self.glb_sha256), "the kit is another GLB's");
        if let Some(m) = &self.masks {
            crate::automotive::masks::check_maps(&m.maps.read(&self.dir)?)?;
            crate::automotive::masks::check_corners(&m.uv.read(&self.dir)?, glb, &self.glb_sha256, m.corners).with_context(|| m.uv.path.clone())?;
        }
        if let Some(c) = self.read_cage()? {
            c.check(glb, &self.glb_sha256).context("the cage")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::automotive::dent_stream::{body_words, level_words};
    use crate::vehicles::{cook_body_with, far_body};

    fn scratch(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("eo-agents-kit-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn vehicle_kit_is_found_by_the_glbs_digest_alone() {
        let root = scratch("find");
        let sha = "ab".repeat(32);
        assert!(at(&root, &sha).unwrap().is_none(), "no folder: no kit, and no error");
        assert!(at(&root, "../elsewhere").is_err());
        let dir = root.join(&sha);
        std::fs::create_dir_all(&dir).unwrap();
        let write = |glb: &str| std::fs::write(dir.join("kit.json"), format!(r#"{{"version":1,"glb_sha256":"{glb}","glb_bytes":3,"masks":null,"cage":null,"frames":null,"tyres":null,"left_out":{{"cage":"x"}}}}"#)).unwrap();
        write(&sha);
        let kit = at(&root, &sha.to_uppercase()).unwrap().expect("the car's kit");
        assert_eq!((kit.lods()[0].url.as_str(), kit.left_out["cage"].as_str()), (url(&sha).as_str(), "x"));
        assert!(kit.mask_files().is_none() && kit.read_cage().unwrap().is_none());
        write(&"cd".repeat(32));
        assert!(at(&root, &sha).is_err(), "another car's kit under this one's name");
        assert!(of_url("/assets/vehicles/fleet-v4/sedan-lod0.glb").unwrap().is_none(), "a fleet body has no kit");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Every kit in this checkout's folder, against the GLB it was made from: the files check
    /// out, and the car as the game cooks it takes them (corners, weights at every level,
    /// frames' bounds). `EO_VEHICLE_KIT_GLBS` lists the GLBs (`:` between them); a checkout
    /// with no kits has nothing to check.
    #[test]
    fn vehicle_kits_fit_their_cars() {
        let glbs = std::env::var("EO_VEHICLE_KIT_GLBS").unwrap_or_default();
        let lamps = crate::vehicles::LampColours::from_js(&crate::catalog::AgentsJs::load().unwrap());
        for path in glbs.split(':').filter(|p| !p.is_empty()) {
            let glb = std::fs::read(path).unwrap();
            let sha = eo_assets::glb::sha256_hex(&glb);
            let t = std::time::Instant::now();
            let kit = of(&sha).unwrap().unwrap_or_else(|| panic!("{path} has no kit"));
            let cage = kit.read_cage().unwrap();
            let read_ms = t.elapsed().as_secs_f64() * 1e3;
            kit.verify(&glb).unwrap();
            let body = cook_body_with(&glb, &lamps, true).unwrap();
            // the masks: every opaque index in one run, each run's corners in the file
            if let Some(m) = &kit.masks {
                let runs = body.corner_runs.as_ref().expect("each corner has one place");
                let mut next = 0;
                for r in runs.iter().filter(|r| !r.glass) {
                    assert_eq!(r.start, next);
                    next += r.count;
                    assert!(u64::from(r.corner + r.count) <= m.corners);
                }
                assert_eq!(next as usize, body.opaque.len());
            }
            // the cage: the finest level's weights, and the coarser levels' from them
            let (mut finest_ms, mut level_ms, mut cached_ms) = (0.0, 0.0, 0.0);
            let cache = scratch(&sha[..8]);
            if let Some(cage) = &cage {
                let t = std::time::Instant::now();
                let words = body_words(cage, &body.prims, body.vertices.len()).unwrap();
                finest_ms = t.elapsed().as_secs_f64() * 1e3;
                for (triangles, error) in [(22_000, 0.035), (6_000, 0.08)] {
                    let level = far_body(&body, triangles, error);
                    let mine = std::time::Instant::now();
                    let got = level_words(&body.vertices, &words, &level.vertices).unwrap();
                    level_ms += mine.elapsed().as_secs_f64() * 1e3;
                    assert_eq!(kit.level_words(&cache, &body.vertices, &words, &level.vertices).unwrap(), got);
                    // the next launch reads them: the finest level's are not looked at
                    let mine = std::time::Instant::now();
                    assert_eq!(kit.level_words(&cache, &[], &[], &level.vertices).unwrap(), got);
                    cached_ms += mine.elapsed().as_secs_f64() * 1e3;
                    let full = |w: &[u32; 4]| w.iter().map(|x| x >> 16).sum::<u32>();
                    let turning = |v: &crate::AgentVertex| (1..=8).contains(&((v.tag >> 16) & 0xff));
                    for (v, w) in level.vertices.iter().zip(&got) {
                        assert_eq!(full(w), if turning(v) { 0 } else { 65535 }, "a wheel moves, or a panel does not");
                    }
                }
            }
            std::fs::remove_dir_all(&cache).unwrap();
            // the frames: made for a body of this size, their origins on it
            if let Some(f) = &kit.frames {
                for axis in 0..3 {
                    assert!((f.bounds[0][axis] - body.min[axis]).abs() < 0.03 && (f.bounds[1][axis] - body.max[axis]).abs() < 0.03, "{:?} against {:?} {:?}", f.bounds, body.min, body.max);
                }
                for (name, fr) in &f.frames {
                    assert!((0..3).all(|k| fr.origin[k] >= body.min[k] - 1e-3 && fr.origin[k] <= body.max[k] + 1e-3), "{name}: {:?}", fr.origin);
                }
            }
            // the tyres: about their own pivots, as the wheels are drawn
            if let Some(t) = &kit.tyres {
                assert_eq!(t.lods.len(), 2);
                for (i, w) in ["FL", "FR", "RL", "RR"].iter().enumerate() {
                    let r = t.lods[0].wheels[*w][0].outer_radius_mm / 1e3;
                    let up = f64::from(body.pivots[i].unwrap()[1]);
                    assert!((r - up).abs() < 0.03, "{w}: a radius of {r:.3} m, its centre {up:.3} m up");
                }
            }
            eprintln!(
                "kit {}: read {read_ms:.1} ms, the finest level's weights {finest_ms:.1} ms, two levels' {level_ms:.1} ms, cached {cached_ms:.1} ms; masks {}, cage points {:?}, frames {:?}, tyres {:?}, left out {:?}",
                &sha[..12],
                kit.masks.is_some(),
                cage.as_ref().map(|c| c.points.len()),
                kit.frames.as_ref().map(|f| f.frames.iter().map(|(k, v)| format!("{k} on {}", v.on)).collect::<Vec<_>>()),
                kit.tyres.as_ref().map(|t| (&t.kind, &t.brake, &t.tread_face, t.lods[0].wheels["FL"][0].outer_radius_mm)),
                kit.left_out
            );
        }
    }
}
