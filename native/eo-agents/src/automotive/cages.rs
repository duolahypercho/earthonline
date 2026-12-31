//! Each fleet body's crash cage and cage weights (Docs/CAR-MATERIALS-PLAN.md, step CM11).
//!
//! A dent moves a coarse cage of control points (eo-player `crash_marks::cage_offsets`), and
//! each drawn vertex follows the cage points nearest it: `v' = v + sum_i w_i (c_i' - c_i)`, so a
//! cage that does not move leaves every vertex where it was (Kenwright 2023). For each body of a
//! caged set (`CAGED_SETS`, the masked sets of CM8), `scripts/assets/enhance-vehicles/build_cages.py`
//! builds one cage from the finest GLB (points on its convex hull and a grid inside it) and writes
//! `<set>/<body>-lod<k>.cage.bin` for every level of detail: a 96-byte header (`EOCAGE01`, u32
//! version 1, u32 cage points P, u32 vertices N, u32 K, u32 primitives M, u32 rigid vertices,
//! the GLB's SHA-256, the cage's SHA-256), M primitive rows (u32 node index, u32 primitive index,
//! u32 vertex count), P cage points (f32 x, y, z in the glTF scene frame), then N x K u32 words
//! (cage index in the low 16 bits, unorm16 weight in the high 16 bits). The vertices are every
//! POSITION row of every mesh node of the default scene, nodes by node index, primitives in
//! order. A vertex's weights sum to exactly 65535, or are all zero when it is rigid (at or
//! under a `Wheel_*` node: the wheels hang on the suspension, and a dent never moves them).
//!
//! The cages are not in the repository: they live in the folder `EO_VEHICLE_CAGES_ROOT` names,
//! else `external/vehicle-cages/` (`eo_data::external::VEHICLE_CAGES`), filled from the asset
//! store by `build_cages.py --fetch`. `data/vehicle-cages.json` pins them by the URL of the
//! body's finest GLB (bytes and SHA-256 per file, every level of detail).
//!
//! The GLBs are unchanged and no shader reads the cages yet. Registration refuses a caged body
//! whose cages are not listed for its very GLBs, or are present but wrong (a stale digest,
//! another body's files, a vertex table that is not the GLB's, weights that do not sum, a
//! wheel that would move). A body whose cages are not fetched is drawn undented, with a note.
use crate::catalog::Lod;
use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Vec3};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

pub const VEHICLE_CAGES: &str = include_str!("../../data/vehicle-cages.json");

/// The body folders whose bodies must carry cages: the masked sets (fleet-v4, the studio cars).
pub const CAGED_SETS: [&str; 3] = super::masks::MASKED_SETS;

const MAGIC: &[u8; 8] = b"EOCAGE01";
const VERSION: u32 = 1;
const HEADER: usize = 96;
/// A full set of weights: each vertex's unorm16 weights sum to this (or to 0 when rigid).
pub const FULL: u32 = 65535;
/// The nodes whose subtrees are rigid (`vehicles::WHEELS` and everything under them).
const WHEEL: &str = "Wheel_";

/// The cages' folder this run: the folder `EO_VEHICLE_CAGES_ROOT` names, else
/// `<repo_root>/external/vehicle-cages`; None under `--no-external` without the variable.
pub fn root(repo_root: &Path) -> Option<PathBuf> {
    let set = eo_data::external::VEHICLE_CAGES;
    let repo = eo_data::external::default_enabled().then_some(repo_root);
    set.resolve(std::env::var_os(set.env), repo)
}

/// One level of detail's cage file (`data/vehicle-cages.json`).
#[derive(Clone, Debug, Deserialize)]
pub struct CageFile {
    /// The GLB it weights, and that GLB's SHA-256.
    pub url: String,
    pub glb_sha256: String,
    /// Under the cages' folder: `<set>/<file>`.
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub vertices: u64,
    pub rigid_vertices: u64,
}

impl CageFile {
    fn asset(&self) -> eo_assets::AssetRef {
        eo_assets::AssetRef { url: self.path.clone(), sha256: self.sha256.clone(), bytes: self.bytes, storey: None }
    }

    /// The file under the cages' folder `root` (None for a path that would leave it).
    pub fn at(&self, root: &Path) -> Option<PathBuf> {
        let p = Path::new(&self.path);
        p.components().all(|c| matches!(c, Component::Normal(_))).then(|| root.join(p))
    }

    pub fn read(&self, root: &Path) -> Result<Vec<u8>> {
        let p = self.at(root).with_context(|| format!("{} leaves the cages' folder", self.path))?;
        eo_assets::glb::read_verified(&p, &self.asset())
    }
}

/// One body's cage (`data/vehicle-cages.json`, by the URL of its finest GLB).
#[derive(Clone, Debug, Deserialize)]
pub struct BodyCages {
    pub cage_points: u64,
    pub cage_sha256: String,
    /// Every level of detail, finest first.
    pub lods: Vec<CageFile>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Cages {
    pub bodies: BTreeMap<String, BodyCages>,
}

/// What registration found for a body's cages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CageState {
    /// The body is outside the caged sets.
    NotRequired,
    /// Every level's file is here and correct.
    Present,
    /// None is here: the body is drawn undented.
    NotFetched,
}

/// One parsed cage file.
#[derive(Clone, Debug)]
pub struct Cage {
    pub glb_sha256: [u8; 32],
    pub cage_sha256: [u8; 32],
    /// (node index, primitive index, vertex count), in the file's vertex order.
    pub primitives: Vec<[u32; 3]>,
    /// The cage points in the glTF scene frame, metres.
    pub points: Vec<[f32; 3]>,
    /// K (index, unorm16 weight) words per vertex: index in the low 16 bits.
    pub k: usize,
    pub words: Vec<u32>,
    pub rigid: u32,
}

impl Cage {
    pub fn parse(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= HEADER && &b[..8] == MAGIC, "is not a cage file");
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let (version, points, n, k, m, rigid) = (u(8), u(12) as usize, u(16) as usize, u(20) as usize, u(24) as usize, u(28));
        ensure!(version == VERSION, "is version {version}, not {VERSION}");
        ensure!((1..=32).contains(&k) && points <= 1 << 16, "holds {points} cage points, {k} a vertex");
        let want = HEADER + 12 * m + 12 * points + 4 * k * n;
        ensure!(b.len() == want, "holds {} bytes; its header says {want}", b.len());
        let at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let prim0 = HEADER;
        let pts0 = prim0 + 12 * m;
        let w0 = pts0 + 12 * points;
        Ok(Self {
            glb_sha256: b[32..64].try_into()?,
            cage_sha256: b[64..96].try_into()?,
            primitives: (0..m).map(|i| [u(prim0 + 12 * i), u(prim0 + 12 * i + 4), u(prim0 + 12 * i + 8)]).collect(),
            points: (0..points).map(|i| [at(pts0 + 12 * i), at(pts0 + 12 * i + 4), at(pts0 + 12 * i + 8)]).collect(),
            k,
            words: (0..n * k).map(|i| u(w0 + 4 * i)).collect(),
            rigid,
        })
    }

    pub fn vertices(&self) -> usize {
        self.words.len() / self.k
    }

    /// Vertex `v`'s (cage index, unorm16 weight) pairs, nearest first.
    pub fn weights(&self, v: usize) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.words[v * self.k..(v + 1) * self.k].iter().map(|w| ((w & 0xFFFF) as usize, w >> 16))
    }

    /// How far each vertex moves when each cage point moves by `moved` (scene frame, metres):
    /// `sum_i w_i moved_i / 65535`. A rigid vertex never moves.
    pub fn vertex_offsets(&self, moved: &[[f32; 3]]) -> Vec<[f32; 3]> {
        (0..self.vertices())
            .map(|v| {
                let mut o = Vec3::ZERO;
                for (i, w) in self.weights(v).filter(|(_, w)| *w > 0) {
                    o += Vec3::from(moved[i]) * (w as f32 / FULL as f32);
                }
                o.to_array()
            })
            .collect()
    }

    /// The file's own checks, and against the GLB it weights: its header names the GLB, its
    /// vertex table is the GLB's, every index is a cage point, every vertex's weights sum to a
    /// full set, and exactly the vertices under the wheels are rigid.
    pub fn check(&self, glb: &[u8], glb_sha256: &str) -> Result<()> {
        let sha: String = self.glb_sha256.iter().map(|b| format!("{b:02x}")).collect();
        ensure!(sha.eq_ignore_ascii_case(glb_sha256), "belongs to GLB {sha}");
        let points: Vec<u8> = self.points.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        ensure!(eo_assets::glb::sha256_hex(&points).eq_ignore_ascii_case(&hex(&self.cage_sha256)), "its cage points do not match its cage digest");
        // The on-disk cage refers to the source, before any mounts.
        let rest = placed_vertices(glb, &[])?;
        let table: Vec<[u32; 3]> = rest.primitives.clone();
        ensure!(self.primitives == table, "lists {} primitives that are not the GLB's {}", self.primitives.len(), table.len());
        ensure!(self.vertices() == rest.positions.len(), "holds {} vertices; the GLB has {}", self.vertices(), rest.positions.len());
        let mut rigid = 0u32;
        for v in 0..self.vertices() {
            let sum: u32 = self.weights(v).map(|(_, w)| w).sum();
            if let Some((i, _)) = self.weights(v).find(|(i, w)| *w > 0 && *i >= self.points.len()) {
                bail!("vertex {v} follows cage point {i} of {}", self.points.len());
            }
            match (sum, rest.rigid[v]) {
                (FULL, false) => {}
                (0, true) => rigid += 1,
                (_, true) => bail!("vertex {v} is under a wheel and would move (its weights sum to {sum})"),
                (_, false) => bail!("vertex {v}'s weights sum to {sum}, not {FULL}"),
            }
        }
        ensure!(rigid == self.rigid, "holds {} rigid vertices; its header says {}", rigid, self.rigid);
        Ok(())
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// A GLB's vertices in the cages' order, at rest in the scene frame.
pub struct RestVertices {
    pub positions: Vec<[f32; 3]>,
    /// Whether each vertex is at or under a `Wheel_*` node.
    pub rigid: Vec<bool>,
    pub primitives: Vec<[u32; 3]>,
}

/// Every POSITION row of every mesh node of the default scene (nodes by node index, each mesh's
/// primitives in order), placed by its node and any registered plate mount.
pub fn rest_vertices(glb: &[u8]) -> Result<RestVertices> {
    placed_vertices(glb, super::decals::plate_fits(glb)?)
}

fn placed_vertices(glb: &[u8], mounts: &[super::decals::PlateFit]) -> Result<RestVertices> {
    let gltf = eo_assets::material_extensions::parse_glb(glb).map_err(|e| anyhow::anyhow!("glTF parse: {e}"))?;
    let blob = gltf.blob.as_deref().unwrap_or_default();
    let doc = &gltf.document;
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("no scene")?;
    let mut nodes = vec![];
    let mut stack: Vec<_> = scene.nodes().map(|n| (n, Mat4::IDENTITY, false)).collect();
    while let Some((n, parent, under)) = stack.pop() {
        let world = parent * Mat4::from_cols_array_2d(&n.transform().matrix());
        let rigid = under || n.name().is_some_and(|s| s.starts_with(WHEEL));
        stack.extend(n.children().map(|c| (c, world, rigid)));
        nodes.push((n, world, rigid));
    }
    nodes.sort_by_key(|(n, _, _)| n.index());
    let mut out = RestVertices { positions: vec![], rigid: vec![], primitives: vec![] };
    for (node, world, rigid) in nodes {
        let Some(mesh) = node.mesh() else { continue };
        for p in mesh.primitives() {
            ensure!(p.mode() == gltf::mesh::Mode::Triangles, "primitive mode {:?} (triangles only)", p.mode());
            let reader = p.reader(|b| match b.source() {
                gltf::buffer::Source::Bin => Some(blob),
                gltf::buffer::Source::Uri(_) => None,
            });
            let world = match mounts.iter().find(|m| m.node == node.index() && m.primitive == p.index()) {
                Some(m) => m.matrix()? * world,
                None => world,
            };
            let start = out.positions.len();
            out.positions.extend(reader.read_positions().context("primitive without POSITION")?.map(|q| world.transform_point3(Vec3::from(q)).to_array()));
            let count = out.positions.len() - start;
            out.rigid.extend(std::iter::repeat_n(rigid, count));
            out.primitives.push([node.index() as u32, p.index() as u32, count as u32]);
        }
    }
    Ok(out)
}

impl Cages {
    pub fn compiled() -> Result<Self> {
        serde_json::from_str(VEHICLE_CAGES).context("eo-agents/data/vehicle-cages.json")
    }

    /// Whether a body whose finest GLB is at `lod0_url` must carry cages.
    pub fn required(lod0_url: &str) -> bool {
        CAGED_SETS.iter().any(|set| lod0_url.starts_with(set))
    }

    /// The cage files the list names for a body (none when it names none).
    pub fn files(&self, lod0_url: &str) -> Vec<&CageFile> {
        self.bodies.get(lod0_url).map(|b| b.lods.iter().collect()).unwrap_or_default()
    }

    /// Registration of a body's cages, from its levels of detail (finest first), with the cages'
    /// folder `root` (None: no folder this run). A body outside the caged sets passes. One inside
    /// them is refused unless the list names a cage file for each of these very GLBs; when no
    /// file is in `root` it is `NotFetched` (drawn undented); when any is, all must verify, share
    /// one cage, and each check against its GLB (`Cage::check`).
    pub fn verify(&self, root: Option<&Path>, repo_root: &Path, lods: &[Lod]) -> Result<CageState> {
        let Some(lod0) = lods.first() else { return Ok(CageState::NotRequired) };
        if !Self::required(&lod0.url) {
            return Ok(CageState::NotRequired);
        }
        let blocked = |why: String| -> anyhow::Error {
            anyhow::anyhow!("Vehicle registration blocked. {} {why} (build them with scripts/assets/enhance-vehicles/build_cages.py)", lod0.url)
        };
        let Some(b) = self.bodies.get(&lod0.url) else {
            return Err(blocked("has no crash cage".into()));
        };
        let listed: Vec<(&str, &str)> = b.lods.iter().map(|f| (f.url.as_str(), f.glb_sha256.as_str())).collect();
        let shipped: Vec<(&str, &str)> = lods.iter().map(|l| (l.url.as_str(), l.sha256.as_str())).collect();
        if listed.len() != shipped.len() || listed.iter().zip(&shipped).any(|(a, s)| a.0 != s.0 || !a.1.eq_ignore_ascii_case(s.1)) {
            return Err(blocked("has cages built for other GLBs".into()));
        }
        if let Some(f) = b.lods.iter().find(|f| f.at(Path::new("")).is_none()) {
            return Err(blocked(format!("cages: {} leaves the cages' folder", f.path)));
        }
        let Some(root) = root else {
            return Ok(CageState::NotFetched);
        };
        let here: Vec<bool> = b.lods.iter().map(|f| f.at(root).is_some_and(|p| p.exists())).collect();
        if here.iter().all(|h| !h) {
            return Ok(CageState::NotFetched);
        }
        if !here.iter().all(|h| *h) {
            return Err(blocked(format!("cages: only some of its {} files are in {} (fetch them again with build_cages.py --fetch)", here.len(), root.display())));
        }
        for (f, lod) in b.lods.iter().zip(lods) {
            let cage = Cage::parse(&f.read(root).map_err(|e| blocked(format!("cages: {e:#}")))?).map_err(|e| blocked(format!("cages: {} {e:#}", f.path)))?;
            let what = |e: anyhow::Error| blocked(format!("cages: {} {e:#}", f.path));
            if !hex(&cage.cage_sha256).eq_ignore_ascii_case(&b.cage_sha256) || cage.points.len() as u64 != b.cage_points {
                return Err(what(anyhow::anyhow!("holds another cage than its body's")));
            }
            if cage.vertices() as u64 != f.vertices || cage.rigid as u64 != f.rigid_vertices {
                return Err(what(anyhow::anyhow!("holds {} vertices ({} rigid); the list {} ({})", cage.vertices(), cage.rigid, f.vertices, f.rigid_vertices)));
            }
            let glb = crate::catalog::read_verified(repo_root, &lod.asset())?;
            cage.check(&glb, &lod.sha256).map_err(what)?;
        }
        Ok(CageState::Present)
    }
}

/// The note a body drawn without its cages leaves (`library::Meta::vehicle_notes`).
pub fn not_fetched_note(lod0_url: &str, root: Option<&Path>) -> String {
    let at = root.map_or_else(|| "no cages' folder this run".to_string(), |r| r.display().to_string());
    format!("cages not fetched: {lod0_url} is drawn undented ({at}; scripts/assets/enhance-vehicles/build_cages.py --fetch gets them)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::AgentsJs;

    fn repo() -> PathBuf {
        eo_data::DataPaths::discover().unwrap().repo_root
    }

    /// Every caged body of the fleet as the play look draws it (fleet-v4 with the studio cars
    /// over it) and as `--no-studio-cars` draws it: (id, its levels of detail).
    fn caged_bodies() -> Vec<(String, Vec<Lod>)> {
        let mut out: Vec<(String, Vec<Lod>)> = vec![];
        let v4 = AgentsJs::load_fleet(true).unwrap();
        let mut studio = AgentsJs::load_fleet(true).unwrap();
        studio.apply_studio_cars().unwrap();
        let mut patrol = AgentsJs::load_fleet(true).unwrap();
        patrol.apply_sf_patrol_sedan().unwrap();
        for js in [&v4, &studio, &patrol] {
            for (id, b) in &js.vehicles {
                if Cages::required(&b.lods[0].url) && !out.iter().any(|(_, l)| l[0].url == b.lods[0].url) {
                    out.push((id.clone(), b.lods.clone()));
                }
            }
        }
        out
    }

    /// This checkout's cages' folder when it holds every listed file; else None, and a line (a
    /// checkout with nothing fetched is a valid state: those checks are skipped).
    fn fetched() -> Option<PathBuf> {
        let r = root(&repo())?;
        let cages = Cages::compiled().unwrap();
        if cages.bodies.values().flat_map(|b| &b.lods).all(|f| f.at(&r).is_some_and(|p| p.is_file())) {
            Some(r)
        } else {
            eprintln!("vehicle cages are not fetched into {}; skipped", r.display());
            None
        }
    }

    fn lod0(root: &Path, url: &str) -> (Cage, RestVertices) {
        let cages = Cages::compiled().unwrap();
        let f = &cages.bodies[url].lods[0];
        let cage = Cage::parse(&f.read(root).unwrap()).unwrap();
        let glb = std::fs::read(repo().join("public").join(url.trim_start_matches('/'))).unwrap();
        (cage, rest_vertices(&glb).unwrap())
    }

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn scratch(tag: &str) -> Scratch {
        let p = std::env::temp_dir().join(format!("eo-agents-cm11-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p)
    }

    #[test]
    fn automotive_registration_cages_list_every_caged_body() {
        let cages = Cages::compiled().unwrap();
        let bodies = caged_bodies();
        assert_eq!(bodies.len(), 16, "nine fleet-v4 bodies, six studio cars and the new patrol sedan");
        let mut want: Vec<&str> = bodies.iter().map(|(_, l)| l[0].url.as_str()).collect();
        want.sort();
        assert_eq!(cages.bodies.keys().map(String::as_str).collect::<Vec<_>>(), want);
        for (id, lods) in &bodies {
            let b = &cages.bodies[&lods[0].url];
            assert_eq!(b.lods.len(), lods.len(), "{id}: a cage file per level of detail");
            assert!((200..4000).contains(&b.cage_points), "{id}: {} cage points", b.cage_points);
            let set = lods[0].url.trim_start_matches("/assets/vehicles/").split('/').next().unwrap();
            for (f, l) in b.lods.iter().zip(lods) {
                assert_eq!((f.url.as_str(), f.glb_sha256.as_str()), (l.url.as_str(), l.sha256.as_str()), "{id}: cages of another build");
                assert!(f.path.starts_with(&format!("{set}/")) && f.at(Path::new("")).is_some(), "{id}: {}", f.path);
                assert!(f.bytes > 0 && f.sha256.len() == 64 && f.rigid_vertices > 0 && f.rigid_vertices < f.vertices, "{id}: {}", f.path);
            }
        }
    }

    #[test]
    fn automotive_registration_cages_not_fetched_still_draw() {
        let (repo, cages) = (repo(), Cages::compiled().unwrap());
        let js = AgentsJs::load_fleet(true).unwrap();
        let sedan = js.vehicles["sedan"].lods.clone();
        let empty = scratch("empty");
        assert_eq!(cages.verify(None, &repo, &sedan).unwrap(), CageState::NotFetched);
        assert_eq!(cages.verify(Some(&empty.0), &repo, &sedan).unwrap(), CageState::NotFetched);
        assert!(not_fetched_note(&sedan[0].url, Some(&empty.0)).starts_with("cages not fetched: /assets/vehicles/fleet-v4/sedan-lod0.glb"));
        // Not listed, or listed for another build of a level: refused even with nothing fetched.
        let error = Cages::default().verify(Some(&empty.0), &repo, &sedan).unwrap_err().to_string();
        assert!(error.contains("Vehicle registration blocked") && error.contains("no crash cage"), "{error}");
        let mut other = cages.clone();
        other.bodies.get_mut(&sedan[0].url).unwrap().lods[2].glb_sha256 = "0".repeat(64);
        assert!(other.verify(Some(&empty.0), &repo, &sedan).unwrap_err().to_string().contains("other GLBs"));
        let mut out = cages.clone();
        out.bodies.get_mut(&sedan[0].url).unwrap().lods[1].path = "../sedan-lod1.cage.bin".into();
        assert!(out.verify(Some(&empty.0), &repo, &sedan).unwrap_err().to_string().contains("leaves"));
        // fleet-v3's bodies carry none and pass without.
        let bus = AgentsJs::load().unwrap().vehicles["cityBus"].lods.clone();
        assert_eq!(Cages::default().verify(Some(&empty.0), &repo, &bus).unwrap(), CageState::NotRequired);
    }

    #[test]
    fn automotive_registration_cages_cover_every_caged_body() {
        let Some(r) = fetched() else { return };
        let (repo, cages) = (repo(), Cages::compiled().unwrap());
        for (id, lods) in &caged_bodies() {
            let state = cages.verify(Some(&r), &repo, lods).unwrap_or_else(|e| panic!("{id}: {e:#}"));
            assert_eq!(state, CageState::Present, "{id}");
        }
    }

    /// Every vertex of every level's weights sums to one (65535 of 65535), but a wheel's, which
    /// is rigid; a cage that does not move leaves every vertex where it was; a cage moved as one
    /// moves every vertex but the wheels' with it, exactly.
    #[test]
    fn automotive_registration_cages_weights_are_a_partition_of_one() {
        let Some(r) = fetched() else { return };
        let cages = Cages::compiled().unwrap();
        for b in cages.bodies.values() {
            for f in &b.lods {
                let cage = Cage::parse(&f.read(&r).unwrap()).unwrap();
                let mut rigid = 0;
                for v in 0..cage.vertices() {
                    let sum: u32 = cage.weights(v).map(|(_, w)| w).sum();
                    assert!(sum == FULL || sum == 0, "{} vertex {v}: {sum}", f.path);
                    rigid += (sum == 0) as u64;
                }
                assert_eq!(rigid, f.rigid_vertices, "{}", f.path);
                let still = cage.vertex_offsets(&vec![[0.0; 3]; cage.points.len()]);
                assert!(still.iter().all(|o| *o == [0.0; 3]), "{}: a still cage moved a vertex", f.path);
                let shift = [0.125f32, -0.25, 0.5];
                let moved = cage.vertex_offsets(&vec![shift; cage.points.len()]);
                for (v, o) in moved.iter().enumerate() {
                    let sum: u32 = cage.weights(v).map(|(_, w)| w).sum();
                    let want = if sum == 0 { [0.0; 3] } else { shift };
                    assert!(o.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{} vertex {v}: {o:?}", f.path);
                }
            }
        }
    }

    /// A 0.2 m dent at the front left corner stays local: the cage points within half a metre of
    /// the corner go back by up to 0.2 m, and on every body no vertex a metre or more from the
    /// corner moves at all, the rear half and the wheels never, while the corner itself goes back.
    #[test]
    fn automotive_registration_cages_a_corner_dent_stays_local() {
        let Some(r) = fetched() else { return };
        let cages = Cages::compiled().unwrap();
        for url in cages.bodies.keys() {
            let (cage, rest) = lod0(&r, url);
            // The front left corner: the cage point furthest forward and left at bumper height.
            let corner = cage
                .points
                .iter()
                .map(|p| Vec3::from(*p))
                .filter(|p| (p.y - 0.46).abs() < 0.25)
                .max_by(|a, b| (a.x + a.z).total_cmp(&(b.x + b.z)))
                .unwrap();
            let moved: Vec<[f32; 3]> = cage
                .points
                .iter()
                .map(|p| {
                    let t = (Vec3::from(*p) - corner).length() / 0.5;
                    let f = if t < 1.0 { (1.0 - t * t).powi(2) } else { 0.0 };
                    [0.0, 0.0, -0.2 * f]
                })
                .collect();
            let offsets = cage.vertex_offsets(&moved);
            let (mut far_max, mut near_max) = (0.0f32, 0.0f32);
            for ((p, o), rigid) in rest.positions.iter().zip(&offsets).zip(&rest.rigid) {
                let m = Vec3::from(*o).length();
                assert!(m <= 0.2 + 1e-5 && o[0] == 0.0 && o[1] == 0.0 && o[2] <= 0.0, "{url}: {o:?}");
                let d = (Vec3::from(*p) - corner).length();
                if d >= 1.0 || p[2] < 0.0 || *rigid {
                    far_max = far_max.max(m);
                }
                if d < 0.25 {
                    near_max = near_max.max(m);
                }
            }
            assert_eq!(far_max, 0.0, "{url}: a vertex a metre or more from the dent moved");
            assert!(near_max > 0.1, "{url}: the corner moved only {near_max} m");
        }
    }

    #[test]
    fn automotive_registration_cages_refuse_wrong_ones() {
        let Some(r) = fetched() else { return };
        let (repo, cages) = (repo(), Cages::compiled().unwrap());
        let js = AgentsJs::load_fleet(true).unwrap();
        let sedan = js.vehicles["sedan"].lods.clone();
        let coupe = js.vehicles["coupe"].lods.clone();
        let (mine, theirs) = (&cages.bodies[&sedan[0].url], &cages.bodies[&coupe[0].url]);
        let refused = |c: &Cages, root: &Path| c.verify(Some(root), &repo, &sedan).unwrap_err().to_string();
        let place = |src: &CageFile, to: &Path, dst: &CageFile| {
            let d = dst.at(to).unwrap();
            std::fs::create_dir_all(d.parent().unwrap()).unwrap();
            std::fs::copy(src.at(&r).unwrap(), d).unwrap();
        };
        // Only some of the files: refused. All, and right: present.
        let part = scratch("part");
        place(&mine.lods[0], &part.0, &mine.lods[0]);
        assert!(refused(&cages, &part.0).contains("only some"));
        place(&mine.lods[1], &part.0, &mine.lods[1]);
        place(&mine.lods[2], &part.0, &mine.lods[2]);
        assert_eq!(cages.verify(Some(&part.0), &repo, &sedan).unwrap(), CageState::Present);
        // A stale digest in the list: refused.
        let mut stale = cages.clone();
        stale.bodies.get_mut(&sedan[0].url).unwrap().lods[0].sha256 = "0".repeat(64);
        assert!(refused(&stale, &part.0).contains("SHA-256"));
        // Another body's files under this body's names: refused.
        let swapped = scratch("swapped");
        for (t, m) in theirs.lods.iter().zip(&mine.lods) {
            place(t, &swapped.0, m);
        }
        assert!(refused(&cages, &swapped.0).contains("mismatch"));
        // The list naming another body's files for this one: refused by the cage and the header.
        let mut relisted = cages.clone();
        let e = relisted.bodies.get_mut(&sedan[0].url).unwrap();
        for (m, t) in e.lods.iter_mut().zip(&theirs.lods) {
            (m.path, m.sha256, m.bytes, m.vertices, m.rigid_vertices) = (t.path.clone(), t.sha256.clone(), t.bytes, t.vertices, t.rigid_vertices);
        }
        (e.cage_points, e.cage_sha256) = (theirs.cage_points, theirs.cage_sha256.clone());
        assert!(refused(&relisted, &r).contains("belongs to GLB"));
        // Weights that do not sum, a wheel that would move, an index past the cage: refused.
        let f = &mine.lods[2];
        let bytes = f.read(&r).unwrap();
        let glb = crate::catalog::read_verified(&repo, &sedan[2].asset()).unwrap();
        let cage = Cage::parse(&bytes).unwrap();
        cage.check(&glb, &sedan[2].sha256).unwrap();
        let rest = rest_vertices(&glb).unwrap();
        let body = rest.rigid.iter().position(|r| !r).unwrap();
        let wheel = rest.rigid.iter().position(|r| *r).unwrap();
        let mut short = cage.clone();
        short.words[body * short.k] -= 1 << 16;
        assert!(short.check(&glb, &sedan[2].sha256).unwrap_err().to_string().contains("sum to 65534"));
        let mut rolling = cage.clone();
        rolling.words[wheel * rolling.k] = FULL << 16;
        assert!(rolling.check(&glb, &sedan[2].sha256).unwrap_err().to_string().contains("under a wheel"));
        let mut past = cage.clone();
        past.words[body * past.k] = (past.words[body * past.k] & 0xFFFF_0000) | 0xFFFF;
        assert!(past.check(&glb, &sedan[2].sha256).unwrap_err().to_string().contains("follows cage point"));
        // A truncated file: refused by its length.
        assert!(Cage::parse(&bytes[..bytes.len() - 4]).unwrap_err().to_string().contains("header says"));
    }
}
