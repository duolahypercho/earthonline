//! The wheels' records and the tyres' baked tread and sidewall maps (Docs/CAR-MATERIALS-PLAN.md,
//! step CM7).
//!
//! `data/car-wheels.json` holds the wheels' sourced figures in the material record shape
//! (`eo_assets::material_record`): the three tyre types' tread and sidewall designs, the
//! wear bars, the rubber's colour new and bloomed, and each body class's brake rotors and
//! calipers. The parameters a shader will read name their `AG_CM7_*` constant.
//!
//! `scripts/assets/enhance-vehicles/build_treads.py` draws, from those records, each type's
//! `<type>/tread.normal.png` and `<type>/sidewall.normal.png` (4096 x 4096 RGB at 8 bits, a
//! tangent-space normal) and `<type>/tread.hao.png` and `<type>/sidewall.hao.png` (4096 x
//! 4096 RGBA at 8 bits, linear: height, occlusion, a void or lettering mask, a wear-bar or rib
//! mask), and measures every fleet tyre on the shipped GLBs (levels 0 and 1): its radii, its
//! tread band, its modelled grooves, the tiles around it and the knots that lay the map's
//! grooves on the modelled ones. `data/vehicle-treads.json` pins the maps (bytes and SHA-256
//! per file) and keeps the measurements by the URL of each body's finest GLB.
//!
//! The maps are not in the repository: they live in the folder `EO_VEHICLE_TREADS_ROOT`
//! names, else `external/vehicle-treads/` (`eo_data::external::VEHICLE_TREADS`), filled from
//! the asset store by `build_treads.py --fetch`. No shader reads them yet (the plan's CM7
//! shader work, after CM2).
//!
//! Registration refuses a body of the tread sets whose tyres are not measured for its very
//! GLBs, or whose type's maps are present but wrong (a stale digest, another file under the
//! name, the wrong size or colour type, only some of the four). A type whose maps are not
//! fetched leaves its tyres drawn without them, with one note: a checkout with nothing
//! fetched draws every car.
use crate::catalog::Lod;
use anyhow::{Context, Result};
use eo_assets::material_record::RecordSet;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

pub const CAR_WHEELS: &str = include_str!("../../data/car-wheels.json");
pub const VEHICLE_TREADS: &str = include_str!("../../data/vehicle-treads.json");

/// The body folders whose bodies must have measured tyres: every shipped car.
pub const TREAD_SETS: [&str; 4] =
    ["/assets/vehicles/fleet-v3/", "/assets/vehicles/fleet-v4/", "/assets/vehicles/studio-cars/", "/assets/vehicles/patrol-sedan/"];

/// The tyre types, each with its four maps.
pub const TYPES: [&str; 3] = ["passenger", "light_truck", "bus_truck"];

/// The maps' width and height (AGENTS.md: vehicle maps at 4096 x 4096).
pub const TREAD_SIZE: u32 = 4096;

/// The maps' folder this run: the folder `EO_VEHICLE_TREADS_ROOT` names, else
/// `<repo_root>/external/vehicle-treads`; None under `--no-external` without the variable.
pub fn root(repo_root: &Path) -> Option<PathBuf> {
    let set = eo_data::external::VEHICLE_TREADS;
    let repo = eo_data::external::default_enabled().then_some(repo_root);
    set.resolve(std::env::var_os(set.env), repo)
}

/// The wheels' records, checked (sources, bounds, one constant each).
pub fn wheel_records() -> Result<RecordSet> {
    RecordSet::parse(CAR_WHEELS).context("eo-agents/data/car-wheels.json")
}

/// (CM7's shader half, `--car-wheel-master`) The wheels' records as this run reads them
/// (`eo_data::tables`: inside the build's folder the checkout's file, else the binary's
/// copy), for the shader constants they name (`records::SHADER_SETS`). A missing table
/// stops the program, naming it.
pub fn wheels_text() -> &'static str {
    eo_data::tables::text("eo-agents/data/car-wheels.json").unwrap_or_else(|e| panic!("car wheels: {e:#}"))
}

/// (CM7's shader half) `data/car-calipers.json`, the floating calipers' finish, as this run
/// reads it (as [`wheels_text`]). Apart from car-wheels.json, whose digest the tread maps'
/// list pins.
pub fn calipers_text() -> &'static str {
    eo_data::tables::text("eo-agents/data/car-calipers.json").unwrap_or_else(|e| panic!("car calipers: {e:#}"))
}

/// The floating calipers' records as compiled in (tests).
pub const CAR_CALIPERS: &str = include_str!("../../data/car-calipers.json");

#[derive(Clone, Debug, Deserialize)]
pub struct MapFile {
    /// Under the maps' folder: `<type>/<part>.<normal|hao>.png`.
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

impl MapFile {
    fn asset(&self) -> eo_assets::AssetRef {
        eo_assets::AssetRef { url: self.path.clone(), sha256: self.sha256.clone(), bytes: self.bytes, storey: None }
    }

    /// The file under the maps' folder `root` (None for a path that would leave it).
    pub fn at(&self, root: &Path) -> Option<PathBuf> {
        let p = Path::new(&self.path);
        p.components().all(|c| matches!(c, Component::Normal(_))).then(|| root.join(p))
    }

    /// The file's bytes under the maps' folder `root`, checked against the list (bytes, SHA-256).
    pub fn read(&self, root: &Path) -> Result<Vec<u8>> {
        let p = self.at(root).with_context(|| format!("{} leaves the maps' folder", self.path))?;
        eo_assets::glb::read_verified(&p, &self.asset())
    }
}

/// One part's pair of maps, with the figures the shader lays them by.
#[derive(Clone, Debug, Deserialize)]
pub struct PartMaps {
    pub normal: MapFile,
    pub hao: MapFile,
    /// Tread: the tile's length around the tyre (mm; the tile is as long as it is wide).
    #[serde(default)]
    pub tile_length_mm: Option<f64>,
    /// Sidewall: the tile's length around the tyre at mid-sidewall (mm, 180 degrees).
    #[serde(default)]
    pub length_mm: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TypeMaps {
    pub tread: PartMaps,
    pub sidewall: PartMaps,
}

impl TypeMaps {
    /// The four files, each with the colour type it must have.
    pub fn files(&self) -> [(&MapFile, png::ColorType); 4] {
        use png::ColorType::{Rgb, Rgba};
        [(&self.tread.normal, Rgb), (&self.tread.hao, Rgba), (&self.sidewall.normal, Rgb), (&self.sidewall.hao, Rgba)]
    }
}

/// One tyre as measured on a level of detail (mm, across the tyre outboard positive from the
/// wheel's pivot).
#[derive(Clone, Debug, Deserialize)]
pub struct Tyre {
    pub axial_mm: [f64; 2],
    pub band_mm: [f64; 2],
    pub outer_radius_mm: f64,
    pub bead_radius_mm: f64,
    /// The sidewalls' tops, inboard then outboard.
    pub shoulder_radius_mm: [f64; 2],
    /// `ribbed`, `patterned` or `slick`.
    pub tread: String,
    pub grooves_mm: Vec<f64>,
    /// Tread tiles around the tyre.
    pub tread_tiles: u32,
    /// [map mm, mesh mm] pairs, piecewise linear across the tread.
    pub knots_mm: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct LodTyres {
    pub url: String,
    pub sha256: String,
    /// By wheel (`FL`, `FR`, `RL`, `RR`), each wheel's tyres from inboard to outboard.
    pub wheels: BTreeMap<String, Vec<Tyre>>,
}

/// One body's tyres (`data/vehicle-treads.json`, by the URL of its finest GLB).
#[derive(Clone, Debug, Deserialize)]
pub struct BodyTreads {
    pub set: String,
    pub body: String,
    /// The SHA-256 of the finest GLB the tyres were measured on.
    pub glb_sha256: String,
    /// The tyre type: one of [`TYPES`].
    #[serde(rename = "type")]
    pub kind: String,
    /// The brake record in `car-wheels.json`.
    pub brake: String,
    /// `on`: the tread map is laid on the tread face; `off`: the sidewall map only.
    pub tread_face: String,
    pub why: String,
    /// The levels of detail that carry the maps, finest first.
    pub lods: Vec<LodTyres>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Treads {
    pub mapped_lods: usize,
    pub types: BTreeMap<String, TypeMaps>,
    pub bodies: BTreeMap<String, BodyTreads>,
}

/// An imported car's measured tyres, by the name its kit gives its body (`masks::kit`; None
/// for a fleet body's URL, and for a kit without them).
pub fn kit_tyres(url: &str) -> Result<Option<BodyTreads>> {
    Ok(super::masks::kit::of_url(url)?.and_then(|k| k.tyres))
}

/// What registration found for a type's maps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreadState {
    /// All four are here and correct.
    Present,
    /// None is here: the type's tyres are drawn without them.
    NotFetched,
}

fn blocked(url: &str, why: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("Vehicle registration blocked. {url} {why} (bake them with scripts/assets/enhance-vehicles/build_treads.py)")
}

impl Treads {
    pub fn compiled() -> Result<Self> {
        serde_json::from_str(VEHICLE_TREADS).context("eo-agents/data/vehicle-treads.json")
    }

    /// Whether a body whose finest GLB is at `lod0_url` must have measured tyres.
    pub fn required(lod0_url: &str) -> bool {
        TREAD_SETS.iter().any(|set| lod0_url.starts_with(set))
    }

    /// Every map file the list names.
    pub fn files(&self) -> Vec<&MapFile> {
        self.types.values().flat_map(|t| t.files().map(|(f, _)| f)).collect()
    }

    /// A body's measured tyres, from its levels of detail: None outside the tread sets; an
    /// error unless the list measured this very build of each level that carries the maps,
    /// and names a type it has maps for.
    pub fn body(&self, lods: &[Lod]) -> Result<Option<&BodyTreads>> {
        let Some(lod0) = lods.first().filter(|l| Self::required(&l.url)) else {
            return Ok(None);
        };
        let Some(b) = self.bodies.get(&lod0.url) else {
            return Err(blocked(&lod0.url, "has no measured tyres"));
        };
        if !self.types.contains_key(&b.kind) {
            return Err(blocked(&lod0.url, format!("has tyre type {:?}, which has no maps", b.kind)));
        }
        let mapped = lods.iter().take(self.mapped_lods.max(1)).collect::<Vec<_>>();
        if b.lods.len() != mapped.len() {
            return Err(blocked(&lod0.url, format!("has {} measured levels, the body {}", b.lods.len(), mapped.len())));
        }
        for (m, l) in b.lods.iter().zip(mapped) {
            if m.url != l.url || !m.sha256.eq_ignore_ascii_case(&l.sha256) {
                return Err(blocked(&lod0.url, format!("has tyres measured on another build ({} {})", m.url, m.sha256)));
            }
        }
        Ok(Some(b))
    }

    /// Registration of a type's four maps, with the maps' folder `root` (None: no folder this
    /// run). `NotFetched` when none is in `root`; `Present` when all four verify (bytes and
    /// SHA-256) and are 4096 x 4096 PNGs at 8 bits, RGB for the normals and RGBA for the
    /// others; an error otherwise.
    pub fn verify_type(&self, kind: &str, root: Option<&Path>) -> Result<TreadState> {
        let at = format!("tread maps of {kind}:");
        let t = self.types.get(kind).with_context(|| format!("{at} not listed"))?;
        let files = t.files();
        if let Some((f, _)) = files.iter().find(|(f, _)| f.at(Path::new("")).is_none()) {
            anyhow::bail!("{at} {} leaves the maps' folder", f.path);
        }
        let Some(root) = root else {
            return Ok(TreadState::NotFetched);
        };
        let here = files.iter().filter(|(f, _)| f.at(root).is_some_and(|p| p.exists())).count();
        if here == 0 {
            return Ok(TreadState::NotFetched);
        }
        anyhow::ensure!(
            here == files.len(),
            "{at} only {here} of {} are in {} (fetch them again with build_treads.py --fetch)",
            files.len(),
            root.display()
        );
        for (f, colour) in files {
            let bytes = f.read(root).map_err(|e| anyhow::anyhow!("{at} {e:#}"))?;
            let reader = png::Decoder::new(std::io::Cursor::new(&bytes[..]))
                .read_info()
                .with_context(|| format!("{at} {} is not a PNG", f.path))?;
            let info = reader.info();
            anyhow::ensure!(
                (info.width, info.height) == (TREAD_SIZE, TREAD_SIZE) && info.color_type == colour && info.bit_depth == png::BitDepth::Eight,
                "{at} {} is {}x{} {:?} {:?}, not {TREAD_SIZE}x{TREAD_SIZE} {colour:?} at 8 bits",
                f.path,
                info.width,
                info.height,
                info.color_type,
                info.bit_depth
            );
        }
        Ok(TreadState::Present)
    }
}

/// Registration of every body's tyres (vehicle id -> its finest level and the rest): the
/// bodies refused, with the reason (`Meta::missing`), and one note a type whose maps are not
/// fetched (`Meta::vehicle_notes`).
pub fn register<'a>(
    treads: &Treads,
    root: Option<&Path>,
    bodies: impl IntoIterator<Item = (&'a String, &'a [Lod])>,
) -> (BTreeMap<String, String>, Vec<String>) {
    let states: BTreeMap<&str, Result<TreadState>> = std::thread::scope(|s| {
        let hs: Vec<_> = TYPES.iter().map(|k| (*k, s.spawn(move || treads.verify_type(k, root)))).collect();
        hs.into_iter().map(|(k, h)| (k, h.join().expect("tread map check thread"))).collect()
    });
    let mut refused = BTreeMap::new();
    let mut unfetched: BTreeMap<&str, usize> = BTreeMap::new();
    for (id, lods) in bodies {
        match treads.body(lods) {
            Err(e) => {
                refused.insert(id.clone(), format!("{e:#}"));
            }
            Ok(None) => {}
            Ok(Some(b)) => match states.get_key_value(b.kind.as_str()) {
                Some((_, Ok(TreadState::Present))) => {}
                Some((kind, Ok(TreadState::NotFetched))) => *unfetched.entry(kind).or_default() += 1,
                Some((_, Err(e))) => {
                    refused.insert(id.clone(), format!("{:#}", blocked(&lods[0].url, format!("{e:#}"))));
                }
                None => {
                    refused.insert(id.clone(), format!("{:#}", blocked(&lods[0].url, format!("has tyre type {:?}", b.kind))));
                }
            },
        }
    }
    let notes = unfetched.into_iter().map(|(k, n)| not_fetched_note(k, n, root)).collect();
    (refused, notes)
}

/// The note a type drawn without its maps leaves (`library::Meta::vehicle_notes`).
pub fn not_fetched_note(kind: &str, bodies: usize, root: Option<&Path>) -> String {
    let at = root.map_or_else(|| "no maps' folder this run".to_string(), |r| r.display().to_string());
    let noun = if bodies == 1 { "body" } else { "bodies" };
    format!(
        "treads not fetched: the {kind} tyres of {bodies} {noun} are drawn without their tread maps ({at}; scripts/assets/enhance-vehicles/build_treads.py --fetch gets them)"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::AgentsJs;

    /// CM2's constants (`car-finishes.json`, vehicles/car-materials-cm2): the wheels' records
    /// sit beside them and must not set them again.
    const CM2_CONSTANTS: [&str; 9] = [
        "AG_CAR_RUBBER",
        "AG_CAR_LETTERING",
        "AG_CAR_ROAD_DUST",
        "AG_CF_WET_RUBBER_ROUGH",
        "AG_CAR_BRAKE_DUST",
        "AG_CF_CALIPER_SHARE",
        "AG_CF_CALIPER_IRON",
        "AG_CF_CALIPER_BLACK",
        "AG_CF_CALIPER_RED",
    ];

    fn repo() -> PathBuf {
        eo_data::DataPaths::discover().unwrap().repo_root
    }

    /// Every body of the tread sets, each with its levels, as any fleet switch draws it: fleet-v3,
    /// fleet-v4 over it, and the studio cars over that.
    fn tread_bodies() -> Vec<(String, Vec<Lod>)> {
        let mut out: Vec<(String, Vec<Lod>)> = vec![];
        let v3 = AgentsJs::load().unwrap();
        let v4 = AgentsJs::load_fleet(true).unwrap();
        let mut studio = AgentsJs::load_fleet(true).unwrap();
        studio.apply_studio_cars().unwrap();
        let mut patrol = AgentsJs::load_fleet(true).unwrap();
        patrol.apply_sf_patrol_sedan().unwrap();
        for js in [&v3, &v4, &studio, &patrol] {
            for (id, b) in &js.vehicles {
                if Treads::required(&b.lods[0].url) && !out.iter().any(|(_, l)| l[0].url == b.lods[0].url) {
                    out.push((id.clone(), b.lods.clone()));
                }
            }
        }
        out
    }

    /// This checkout's maps' folder when it holds every listed file; else None, and a line.
    fn fetched() -> Option<PathBuf> {
        let r = root(&repo())?;
        if Treads::compiled().unwrap().files().iter().all(|f| f.at(&r).is_some_and(|p| p.is_file())) {
            Some(r)
        } else {
            eprintln!("vehicle tread maps are not fetched into {}; skipped", r.display());
            None
        }
    }

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn scratch(tag: &str) -> Scratch {
        let p = std::env::temp_dir().join(format!("eo-agents-cm7-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p)
    }
    fn place(from: &Path, src: &MapFile, to: &Path, dst: &MapFile) {
        let d = dst.at(to).unwrap();
        std::fs::create_dir_all(d.parent().unwrap()).unwrap();
        std::fs::copy(src.at(from).unwrap(), d).unwrap();
    }

    #[test]
    fn automotive_wheels_records_parse() {
        let set = wheel_records().unwrap();
        assert_eq!(set.set, "car-wheels");
        let constants: Vec<&str> = set.shader_constants().map(|(w, _, _)| w).collect();
        assert!(!constants.is_empty());
        for w in &constants {
            assert!(w.starts_with("AG_CM7_"), "{w}: the wheels' constants are CM7's own");
            assert!(!CM2_CONSTANTS.contains(w), "{w} is CM2's");
        }
        for kind in TYPES {
            for part in ["tread", "sidewall"] {
                assert!(set.get(&format!("car/{part}/{kind}")).is_some(), "car/{part}/{kind}");
            }
        }
        assert!(set.get("car/tread/wear-bars").is_some() && set.get("car/tyre/rubber").is_some());
        // Every body's brake record is in the set, and the maps were baked from these very records.
        let treads = Treads::compiled().unwrap();
        for (url, b) in &treads.bodies {
            assert!(set.get(&b.brake).is_some(), "{url}: {}", b.brake);
        }
        let pin: serde_json::Value = serde_json::from_str(VEHICLE_TREADS).unwrap();
        assert_eq!(pin["records"]["sha256"].as_str().unwrap(), eo_assets::glb::sha256_hex(CAR_WHEELS.as_bytes()), "bake the maps again");
    }

    #[test]
    fn automotive_registration_treads_list_every_body() {
        let treads = Treads::compiled().unwrap();
        let bodies = tread_bodies();
        assert_eq!(bodies.len(), 37, "21 fleet-v3 bodies, ten fleet-v4 and five studio cars, and the new patrol sedan");
        let mut want: Vec<&str> = bodies.iter().map(|(_, l)| l[0].url.as_str()).collect();
        want.sort();
        assert_eq!(treads.bodies.keys().map(String::as_str).collect::<Vec<_>>(), want);
        assert_eq!(treads.types.keys().map(String::as_str).collect::<Vec<_>>(), {
            let mut t = TYPES.to_vec();
            t.sort();
            t
        });
        for (id, lods) in &bodies {
            let b = treads.body(lods).unwrap_or_else(|e| panic!("{id}: {e:#}")).unwrap();
            assert!(matches!(b.tread_face.as_str(), "on" | "off"), "{id}");
            for lod in &b.lods {
                for (w, tyres) in &lod.wheels {
                    for t in tyres {
                        assert!(t.bead_radius_mm < t.outer_radius_mm && t.band_mm[0] < t.band_mm[1] && t.tread_tiles >= 6, "{id} {w}");
                        assert!(t.knots_mm.windows(2).all(|k| k[0][0] < k[1][0] && k[0][1] < k[1][1]), "{id} {w}: knots must rise");
                    }
                }
            }
        }
        for f in treads.files() {
            assert!(f.at(Path::new("")).is_some() && f.bytes > 0 && f.sha256.len() == 64, "{}", f.path);
        }
    }

    #[test]
    fn automotive_registration_treads_not_fetched_still_draw() {
        let treads = Treads::compiled().unwrap();
        let js = AgentsJs::load_fleet(true).unwrap();
        let sedan = js.vehicles["sedan"].lods.clone();
        let empty = scratch("empty");
        // No maps' folder, or an empty one: drawn without them, one note a type.
        for kind in TYPES {
            assert_eq!(treads.verify_type(kind, None).unwrap(), TreadState::NotFetched);
            assert_eq!(treads.verify_type(kind, Some(&empty.0)).unwrap(), TreadState::NotFetched);
        }
        let id = "sedan".to_string();
        let (refused, notes) = register(&treads, Some(&empty.0), [(&id, &sedan[..])]);
        assert!(refused.is_empty(), "{refused:?}");
        assert_eq!(notes.len(), 1);
        assert!(notes[0].starts_with("treads not fetched: the passenger tyres of 1 body are"), "{}", notes[0]);
        // Not measured, or measured on another build: refused even with nothing fetched.
        let error = Treads::default().body(&sedan).unwrap_err().to_string();
        assert!(error.contains("Vehicle registration blocked") && error.contains("no measured tyres"), "{error}");
        let mut other = treads.clone();
        other.bodies.get_mut(&sedan[0].url).unwrap().lods[1].sha256 = "0".repeat(64);
        assert!(other.body(&sedan).unwrap_err().to_string().contains("another build"));
        let (refused, _) = register(&other, Some(&empty.0), [(&id, &sedan[..])]);
        assert!(refused["sedan"].contains("another build"));
        // A listed path that would leave the maps' folder: refused.
        let mut out = treads.clone();
        out.types.get_mut("passenger").unwrap().tread.hao.path = "../tread.hao.png".into();
        assert!(out.verify_type("passenger", Some(&empty.0)).unwrap_err().to_string().contains("leaves"));
        // A car outside the tread sets passes without.
        let robo = AgentsJs::load().unwrap().vehicles["roboCab"].lods.clone();
        assert!(!Treads::required(&robo[0].url));
        assert!(Treads::default().body(&robo).unwrap().is_none());
    }

    #[test]
    fn automotive_registration_treads_refuse_wrong_ones() {
        let Some(r) = fetched() else { return };
        let treads = Treads::compiled().unwrap();
        let mine = &treads.types["passenger"];
        let refused = |t: &Treads, root: &Path| t.verify_type("passenger", Some(root)).unwrap_err().to_string();
        // Some of the four: refused.
        let half = scratch("half");
        place(&r, &mine.tread.normal, &half.0, &mine.tread.normal);
        place(&r, &mine.tread.hao, &half.0, &mine.tread.hao);
        assert!(refused(&treads, &half.0).contains("only 2 of 4"));
        // All four, and right: present.
        place(&r, &mine.sidewall.normal, &half.0, &mine.sidewall.normal);
        place(&r, &mine.sidewall.hao, &half.0, &mine.sidewall.hao);
        assert_eq!(treads.verify_type("passenger", Some(&half.0)).unwrap(), TreadState::Present);
        // A stale digest in the list: refused, and the type's bodies with it.
        let mut stale = treads.clone();
        stale.types.get_mut("passenger").unwrap().sidewall.hao.sha256 = "0".repeat(64);
        assert!(refused(&stale, &half.0).contains("SHA-256"));
        let js = AgentsJs::load_fleet(true).unwrap();
        let (id, sedan) = ("sedan".to_string(), js.vehicles["sedan"].lods.clone());
        let (blocked, _) = register(&stale, Some(&half.0), [(&id, &sedan[..])]);
        assert!(blocked["sedan"].starts_with("Vehicle registration blocked. /assets/vehicles/fleet-v4/sedan-lod0.glb"), "{blocked:?}");
        // Another type's file under this one's name: refused.
        let swapped = scratch("swapped");
        for (f, _) in mine.files() {
            place(&r, f, &swapped.0, f);
        }
        place(&r, &treads.types["bus_truck"].tread.normal, &swapped.0, &mine.tread.normal);
        assert!(refused(&treads, &swapped.0).contains("mismatch"));
        // The list naming a hao map as the normal map (pinned as it is): refused by its colour type.
        let mut relisted = treads.clone();
        let p = relisted.types.get_mut("passenger").unwrap();
        p.tread.normal = MapFile { path: p.tread.normal.path.clone(), ..p.tread.hao.clone() };
        let wrong = scratch("colour");
        for (f, _) in mine.files() {
            place(&r, f, &wrong.0, f);
        }
        place(&r, &mine.tread.hao, &wrong.0, &mine.tread.normal);
        assert!(refused(&relisted, &wrong.0).contains("not 4096x4096 Rgb"));
        // Maps of the wrong size, pinned as they are: refused.
        let mut bytes = vec![];
        {
            let mut enc = png::Encoder::new(&mut bytes, 16, 16);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&[0u8; 16 * 16 * 3]).unwrap();
        }
        std::fs::write(mine.tread.normal.at(&wrong.0).unwrap(), &bytes).unwrap();
        let mut sized = treads.clone();
        let n = &mut sized.types.get_mut("passenger").unwrap().tread.normal;
        (n.sha256, n.bytes) = (eo_assets::glb::sha256_hex(&bytes), bytes.len() as u64);
        assert!(refused(&sized, &wrong.0).contains("is 16x16"));
    }

    #[test]
    fn automotive_registration_treads_present_when_fetched() {
        let Some(r) = fetched() else { return };
        let treads = Treads::compiled().unwrap();
        for kind in TYPES {
            assert_eq!(treads.verify_type(kind, Some(&r)).unwrap_or_else(|e| panic!("{e:#}")), TreadState::Present, "{kind}");
        }
        let bodies = tread_bodies();
        let (refused, notes) = register(&treads, Some(&r), bodies.iter().map(|(id, l)| (id, &l[..])));
        assert!(refused.is_empty() && notes.is_empty(), "{refused:?} {notes:?}");
    }
}
