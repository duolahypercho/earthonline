//! Opt-in, locally cooked MetaHuman NPCs. The cache, bind, clips and
//! original player / avatar slots remain owned by the base library.
use super::{
    AgentMaterial, AgentVertex, Atlas, Builder, CookedTier, HdHeadLayer, HeroModelMeta,
    HeroVertexExtra, Library,
};
use crate::morphs::{CookedMorphs, finalize_morphs, pack_morph_delta};
use crate::{M_ATLAS, M_HERO_HEAD, skeleton};
use anyhow::{Context, Result, ensure};
use super::people_lod::{self, valid_chart};
use glam::Vec3;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

mod actions;
mod atlas_transfer;
mod collection;
mod envelope;
mod eye_chart;
pub mod expressions;
mod fit;
mod garment;
mod groom_map;
mod haircut;
mod head_page;
mod knee_lod;
mod lining;
mod laces;
mod lashes;
mod lips;
mod proportions;
mod root_shadow;
mod scalp;

/// Maximum number of named roles in a local cast manifest.
pub const MAX_NAMED_ACTORS: usize = 8;

/// Rest adjustments for compatible close portraits. A haircut by itself
/// retains every authored facial landmark and the full brow diameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortraitStyle {
    pub hair: crate::PortraitHair,
    /// Share of the soft cheek, jaw and chin shape, from zero to one.
    pub contour: f32,
    /// Diameter relative to each authored brow, from one half to one.
    pub brow_width: f32,
}

impl From<crate::PortraitHair> for PortraitStyle {
    fn from(hair: crate::PortraitHair) -> Self {
        Self { hair, contour: 0., brow_width: 1. }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Portrait {
    hair: crate::PortraitHair,
    build: Option<crate::humans::Build>,
    mesh: Option<u32>,
    speech_rig: bool,
    stature_m: Option<f32>,
    crown_y: Option<f32>,
}

#[derive(Debug, Clone)]
struct FittedModel {
    knees: Option<fit::KneeBinding>,
    rest: Box<crate::pose_pool::actor_retarget::ActorRest>,
    lod1_sources: Vec<u32>,
    reduced_trace: Option<(u32, Vec<u32>)>,
}

#[derive(Debug, Clone, Default)]
pub struct Installed {
    /// Fingerprint of the exact local cast, including the hashes of its components.
    pub manifest_sha256: String,
    pub fit_sha256: Option<String>,
    /// First actor's values for the single-actor status and capture APIs.
    /// Rendering and poses use the model-specific lookups below.
    pub speech_rig: bool,
    /// First actor's additional live mesh. The four ordinary crowd meshes keep their IDs.
    pub portrait_mesh: Option<u32>,
    pub stature_m: Option<f32>,
    /// Mesh-space crown height. The fitted outsole may sit below the bind origin.
    pub(crate) crown_y: Option<f32>,
    fitted: BTreeMap<u32, FittedModel>,
    pub models: Vec<u32>,
    pub names: Vec<String>,
    pub first_pool: usize,
    pub(crate) appearances: Option<collection::Registry>,
    portraits: BTreeMap<u32, Portrait>,
    // Resident heads share a layer only when a 4K portrait is also loaded.
    tiled_heads: bool,
    // Content digests may differ across exports of exactly the same face.
    faces: Vec<Option<FaceKey>>,
    // One entry per verified source before attaching garments and grooms.
    origins: Vec<HeadOrigin>,
    // Local indices into the same vertex/morph streams, keyed by mesh ID.
    // These authored translucent surfaces have no opaque crowd material.
    pub(crate) eye_overlays: BTreeMap<u32, Vec<u32>>,
    // Source model of the optical charts, independent of the fitted identity.
    optical_sources: BTreeMap<u32, u32>,
}

/// Both simplifications select original vertices independently. Preserve any
/// source needed only by the ray mesh at the end of the live vertex stream.
/// These vertices have no raster indices and need no duplicate triangles.
fn trace_sources(sources: &mut Vec<u32>, ray: &[u32], full_count: usize) -> Result<Vec<u32>> {
    let mut inverse = vec![u32::MAX; full_count];
    for (index, &source) in sources.iter().enumerate() {
        let dst = inverse.get_mut(source as usize).context("invalid live portrait vertex")?;
        *dst = index as u32;
    }
    let mut local = Vec::with_capacity(ray.len());
    for &source in ray {
        let index = inverse.get_mut(source as usize).context("invalid ray portrait vertex")?;
        if *index == u32::MAX {
            *index = sources.len() as u32;
            sources.push(source);
        }
        local.push(*index);
    }
    Ok(local)
}

impl Installed {
    /// The model supplying this appearance's measured iris and sclera.
    /// For a paired resident this is the lead model, even when its face differs.
    pub fn optical_source(&self, model: u32) -> Option<u32> {
        self.optical_sources.get(&model).copied()
    }

    fn register_portrait(&mut self, model: u32, portrait: Portrait) {
        if self.portraits.is_empty() {
            self.portrait_mesh = portrait.mesh;
            self.speech_rig = portrait.speech_rig;
            self.stature_m = portrait.stature_m;
            self.crown_y = portrait.crown_y;
        }
        self.portraits.insert(model, portrait);
    }

    #[cfg(test)]
    pub(crate) fn test_portraits(models: [u32; 2]) -> Self {
        let mut cast = Self {
            models: models.to_vec(),
            names: vec!["A".into(), "B".into()],
            ..Default::default()
        };
        cast.register_portrait(models[0], Portrait {
            hair: crate::PortraitHair::Bun,
            build: None,
            mesh: Some(17),
            speech_rig: true,
            stature_m: Some(1.72),
            crown_y: Some(1.71),
        });
        cast.register_portrait(models[1], Portrait {
            hair: crate::PortraitHair::SidePart,
            build: None,
            mesh: Some(31),
            speech_rig: false,
            stature_m: Some(1.88),
            crown_y: Some(1.87),
        });
        cast
    }

    /// Optional reduced live mesh for this model. Never borrow another head's topology.
    pub fn portrait_mesh_for(&self, model: u32) -> Option<u32> {
        self.portraits.get(&model)?.mesh
    }

    /// Actual cut after the per-target selection and scalp binding.
    pub fn portrait_hair_for(&self, model: u32) -> Option<crate::PortraitHair> {
        self.portraits.get(&model).map(|p| p.hair)
    }

    /// Cooked adult profile, when this head has a compatible body.
    pub fn build_for(&self, model: u32) -> Option<crate::humans::Build> {
        self.portraits.get(&model)?.build
    }

    pub fn scale_for(&self, model: u32) -> Option<f32> {
        let portrait = self.portraits.get(&model)?;
        let height = portrait.build?.height_m;
        eo_data::stature::real().then_some(height * eo_data::groundscale::people() as f32 / portrait.stature_m?)
    }

    /// True only for a head with the compact speech controls installed.
    pub fn speech_rig_for(&self, model: u32) -> bool {
        self.portraits.get(&model).is_some_and(|p| p.speech_rig)
    }

    /// Distance in metres from the sole to the crown, excluding the hair.
    pub fn stature_for(&self, model: u32) -> Option<f32> {
        self.portraits.get(&model)?.stature_m
    }

    /// Height of this head's crown in the original mesh frame.
    pub fn crown_for(&self, model: u32) -> Option<f32> {
        self.portraits.get(&model)?.crown_y
    }

    /// The motion palette stays at 55. Only registered bodies can opt into
    /// additional matrices in the live palette's reserved space.
    pub fn knee_rig(&self, model: u32) -> Option<&crate::dna::knee::Knees> {
        Some(self.fitted.get(&model)?.knees.as_ref()?.solve.as_ref())
    }

    /// A reduction can change the order of skin vertices even when only
    /// hair was edited. Body attributes alone cannot distinguish a finger
    /// from a calf. Check the source row before attaching live influences.
    pub fn validate_knee_vertices(&self, lib: &Library) -> Result<()> {
        for (&model, fitted) in &self.fitted {
            let Some(knees) = &fitted.knees else { continue };
            let part = lib.models.get(model as usize).context("missing fitted model")?;
            let mesh = lib.meshes.get(part.meshes[0] as usize).context("missing fitted mesh")?;
            let body = usize::try_from(mesh.base_vertex)? + knees.offset;
            for &(index, row) in &knees.vertices {
                let at = index as usize;
                let src = body + row as usize;
                let v = lib.vertices.get(at).context("missing knee vertex")?;
                let original = lib.vertices.get(src).context("missing knee source")?;
                let e = lib.hero_extra.get(at).context("missing knee attributes")?;
                ensure!(matches!(e.attrs, [150, _, _, 0x52]) && e.morph_vertex == u32::MAX
                    && v.pos == original.pos && v.joints == original.joints
                    && v.weights == original.weights,
                    "stale knee binding for model {model} at vertex {at}, source {src}");
            }
        }
        Ok(())
    }

    /// Absolute library vertices and their alternate live influences. Both
    /// live resolutions use the same source rows, including ray-only vertices.
    pub fn knee_weights(&self) -> impl Iterator<Item = (u32, crate::dna::knee::KneeWeight)> + '_ {
        self.fitted.values().filter_map(|f| f.knees.as_ref()).flat_map(|k| {
            k.vertices.iter().map(move |&(vertex, row)| {
                (vertex, k.solve.weights()[row as usize].expect("registered knee weight"))
            })
        })
    }

    /// Each bind is registered against that model's exact source surfaces.
    pub(crate) fn rest(&self, model: u32) -> Option<&crate::pose_pool::actor_retarget::ActorRest> {
        Some(&self.fitted.get(&model)?.rest)
    }

    /// Return a bind only for the explicitly fitted actor. The generator's
    /// cache and all other models continue using their original motion groups.
    pub fn actor_bind(&self, model: u32) -> Option<&[[f32; 3]]> {
        self.rest(model).map(|r| r.bind.as_slice())
    }

    /// Return the mesh-local LOD0 vertex ID for each mesh-local LOD1
    /// vertex of the fitted actor, including duplicates created to repair
    /// packed UV charts.
    pub fn actor_lod1_sources(&self, model: u32) -> Option<&[u32]> {
        Some(&self.fitted.get(&model)?.lod1_sources)
    }

    /// Vertex span and mesh-local LOD1 gather for the smaller live mesh.
    pub fn reduced_trace(&self, model: u32) -> Option<(u32, &[u32])> {
        self.fitted.get(&model)?.reduced_trace.as_ref()
            .map(|(count, map)| (*count, map.as_slice()))
    }

    /// Draw m5 attenuation first and the m7 wet margin second, in source order.
    pub fn eye_overlay(&self, mesh: u32) -> &[u32] {
        self.eye_overlays.get(&mesh).map_or(&[], Vec::as_slice)
    }

    pub fn uses_collection(&self) -> bool {
        self.appearances.is_some()
    }

    /// Base head DNA digest. Several fits can use one source.
    pub fn source_head(&self, slot: usize) -> Option<&str> {
        Some(&self.origins.get(self.target_index(slot)?)?.dna)
    }

    /// Stable across repacking, texture resolutions, hair and clothing.
    pub fn fitted_head(&self, slot: usize) -> Option<&str> {
        Some(&self.origins.get(self.target_index(slot)?)?.fit)
    }

    /// Source body classification, independent of the native fit controls.
    pub fn source_male(&self, slot: usize) -> Option<bool> {
        self.origins.get(self.target_index(slot)?)?.male
    }

    /// A resident can share the source identity of a higher detail actor.
    /// Keep its index stable, but never cast that person a second time.
    pub fn shares_face(&self, slot: usize, portraits: &Self) -> bool {
        if let Some(key) = self.fitted_head(slot) {
            return portraits.origins.iter().any(|p| p.fit == key);
        }
        self.target_index(slot)
            .and_then(|i| self.faces.get(i))
            .and_then(Option::as_ref)
            .is_some_and(|face| portraits.faces.iter().flatten().any(|p| p == face))
    }

    /// Zero-based row-major tile in a 4 × 4 page, if this
    /// collection shares its head texture array with full-size portraits.
    pub fn head_tile(&self, model: u32) -> Option<u32> {
        if !self.tiled_heads {
            return None;
        }
        let slot = self.models.iter().position(|&id| id == model)?;
        self.target_index(slot).map(|i| i as u32)
    }

    pub fn target_index(&self, slot: usize) -> Option<usize> {
        self.models.get(slot)?;
        Some(self.appearances.as_ref().map_or(slot, |r| r.target(slot)))
    }

    pub fn target_count(&self) -> usize {
        self.appearances
            .as_ref()
            .map_or(self.models.len(), |r| r.targets())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cast {
    version: u32,
    pivots: Vec<[f32; 3]>,
    actors: Vec<Actor>,
    collection: collection::Collection,
}

#[derive(Clone, Copy, PartialEq)]
enum LocalCast {
    Single,
    Styled,
    Residents(Option<u64>),
    Profiles(u64),
}

impl LocalCast {
    fn material_flags(self, role: u32) -> u32 {
        let mut flags = M_ATLAS | M_HERO_HEAD | (role << crate::M_PERSON_ROLE_SHIFT);
        if (matches!(self, Self::Residents(Some(_)) | Self::Profiles(_)) || crate::unique::on() && matches!(self, Self::Residents(_)))
            && role == crate::M_ROLE_CLOTH
        {
            flags |= crate::M_RESIDENT_DYE;
        }
        flags
    }
}

impl Cast {
    fn validate_portraits(
        &self,
        registry: &collection::Registry,
        mode: LocalCast,
        has_profile: bool,
    ) -> Result<()> {
        let targets = self.actors.len();
        ensure!(targets == 1 || mode == LocalCast::Styled, "expected one actor");
        match self.version {
            1 => ensure!(targets == 1 || !has_profile, "fit requires one actor"),
            2 => ensure!(targets >= 2 && has_profile, "fitted cast requires its fit index"),
            _ => anyhow::bail!("unsupported portrait cast"),
        }
        // The registry already requires every target to be referenced. Equal
        // counts therefore imply exactly one assembled look for each head.
        ensure!(registry.len() == targets, "one assembled look per actor is required");
        let mut heads = BTreeSet::new();
        for actor in &self.actors {
            ensure!(
                actor.hero.res == 4096 && actor.hero.body_res == 2048
                    && actor.sha256.contains_key(scalp::FILE),
                "{} requires a fitted 4K head, 2K body and measured scalp",
                actor.name
            );
            let head = actor.sha256.get("head.eom").context("missing fitted head")?;
            ensure!(valid_sha256(head) && heads.insert(head), "invalid or duplicate fitted head");
        }
        Ok(())
    }
}

// A shared neutral DNA source can produce distinct fitted faces. Prefer the
// identity output when present, and reject a malformed record rather than
// treating it as an older pack without identity outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FaceKey {
    generator: String,
    seed: u64,
    identity: u64,
}

#[derive(Clone, Debug)]
struct HeadOrigin {
    dna: String,
    fit: String,
    male: Option<bool>,
}

impl HeadOrigin {
    fn new(dna: &str, face: Option<&FaceKey>, male: Option<bool>) -> Self {
        // Serialized PCA output can differ between exports of the same fit.
        // Including the input DNA prevents collisions between source sets.
        let fit = face.map_or_else(|| dna.to_owned(), |key| {
            hex_digest(format!("{dna}/{}/{}/{}", key.generator, key.seed, key.identity).as_bytes())
        });
        Self { dna: dna.to_owned(), fit, male }
    }
}

impl FaceKey {
    fn read(proof: &serde_json::Value) -> Option<Self> {
        let id = &proof["inputs"]["identity"];
        Some(Self {
            generator: id["generator_sha256"].as_str().filter(|s| valid_sha256(s))?.to_owned(),
            seed: id["seed"].as_u64()?,
            identity: id["identity"].as_u64()?,
        })
    }
}

fn verify_portrait_identity(
    proof: &serde_json::Value,
    used: &mut BTreeSet<String>,
) -> Result<()> {
    let inputs = &proof["inputs"];
    let value = if inputs.get("identity").is_some() {
        &inputs["identity"]["outputs"][0]["sha256"]
    } else {
        &inputs["face"]["sha256"]
    };
    let digest = value.as_str().filter(|s| valid_sha256(s)).context("invalid portrait identity")?;
    ensure!(used.insert(digest.to_owned()), "duplicate portrait identity");
    Ok(())
}

fn profile_cut(hair: crate::PortraitHair, identity: u64, build: crate::humans::Build) -> crate::PortraitHair {
    use crate::PortraitHair::*;
    // Only the automatic wardrobe uses a starting palette. Any explicit
    // choice can be worn on any head, including the imported source cut.
    let slot = ((identity / 2) % 4) as usize;
    match (hair, build.frame >= 0.) {
        (All, true) => [Waves, Lob, Ponytail, Bun][slot],
        (Varied, true) => [Bun, SidePart, Ponytail, Source][slot],
        (All | Varied, false) => [Source, SidePart, Crop, SidePart][slot],
        _ => hair,
    }
}

fn hair_index(face: Option<&FaceKey>, target: usize) -> usize {
    // Source identities start at one. A solo export has target zero even
    // when the same head appears second in a resident collection.
    face.map_or(target, |key| key.identity.saturating_sub(1) as usize)
}

fn portrait_cut(hair: crate::PortraitHair, target: usize) -> crate::PortraitHair {
    // The first two heads show the bun and side part. Keep the primary cut
    // through changes to the fitted frame, quality level and wardrobe seed.
    let index = match target {
        1 => 3,
        2 => 2,
        _ => target.saturating_add(1),
    };
    hair.resolve(index)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Actor {
    name: String,
    source: String,
    license: String,
    sha256: BTreeMap<String, String>,
    male: Option<bool>,
    hero: Hero,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hero {
    male: bool,
    head_center: [f32; 4],
    eyes: [[f32; 4]; 2],
    iris: u8,
    hair_rgb: [f32; 3],
    melanin: u8,
    res: u32,
    #[serde(default)]
    body_res: u32,
}

fn read_limited(path: &Path, cap: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut out = Vec::new();
    std::fs::File::open(path)
        .with_context(|| path.display().to_string())?
        .take(cap as u64 + 1)
        .read_to_end(&mut out)?;
    ensure!(
        out.len() <= cap,
        "{} exceeds the size limit",
        path.display()
    );
    Ok(out)
}

// Shader texture arrays share a size and are indexed by actor. An absent
// layer before a populated one would sample zero instead of neutral motion.
fn validate_layers(actors: &[Actor]) -> Result<()> {
    let mut layers = actors.iter().map(|a| (a, &a.hero));
    for actor in actors {
        actor.validate()?;
    }
    let Some((base, first)) = layers.next() else {
        return Ok(());
    };
    for (actor, hero) in layers {
        ensure!(
            hero.res == first.res && hero.body_res == first.body_res,
            "mixed texture dimensions"
        );
        ensure!(
            actor.sha256.contains_key("hair.bc3") == base.sha256.contains_key("hair.bc3"),
            "hair maps must be present for every HD actor or none"
        );
        ensure!(
            actor.sha256.contains_key("motion.bc5") == base.sha256.contains_key("motion.bc5"),
            "motion.bc5 must be present for every actor or none"
        );
    }
    Ok(())
}

fn hex_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn valid_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

// A generated collection ships a complete record for each fitted target.
fn verify_collection_record(actor: &Actor, proof: &serde_json::Value) -> Result<()> {
    let inputs = &proof["inputs"];
    for kind in ["face", "body"] {
        let source = &inputs[kind];
        for field in ["origin", "revision", "license", "license_path"] {
            ensure!(
                source[field].as_str().is_some_and(|s| !s.trim().is_empty()),
                "missing {kind} {field}"
            );
        }
        for field in ["sha256", "license_sha256"] {
            ensure!(
                source[field].as_str().is_some_and(valid_sha256),
                "invalid {kind} {field}"
            );
        }
    }
    ensure!(
        proof["name"] == actor.name
            && inputs["face"]["origin"] == actor.source
            && inputs["face"]["license"] == actor.license,
        "target does not match its provenance"
    );
    let parts = proof["parts"].as_object().context("missing part records")?;
    ensure!(parts.len() == collection::PARTS.len(), "wrong part count");
    for name in collection::PARTS {
        let digest = actor.sha256.get(name).context("missing fitted part")?;
        ensure!(
            parts
                .get(name)
                .is_some_and(|part| part["sha256"] == *digest),
            "fitted part {name} does not match its provenance"
        );
    }
    Ok(())
}

// Resolve only the cooker's content-addressed licence records. Do not
// open arbitrary paths supplied by a manifest.
fn verify_licenses(root: &Path, provenance: &serde_json::Value) -> Result<()> {
    let Some(inputs) = provenance.get("inputs") else {
        return Ok(());
    };
    ensure!(inputs.is_object(), "invalid provenance inputs");
    // Garment, fitted identity and material records live below inputs,
    // sometimes inside arrays. Check every reference, reading each
    // shared notice once even when all the parts use the same terms.
    let mut pending = vec![inputs];
    let mut verified = std::collections::BTreeSet::new();
    while let Some(record) = pending.pop() {
        match record {
            serde_json::Value::Array(items) => pending.extend(items),
            serde_json::Value::Object(fields) => pending.extend(fields.values()),
            _ => continue,
        }
        if record.get("license_sha256").is_none() && record.get("license_path").is_none() {
            continue;
        }
        let hash = record["license_sha256"]
            .as_str()
            .context("missing license digest")?;
        ensure!(valid_sha256(hash), "invalid license digest");
        let name = format!("{hash}.txt");
        ensure!(
            record["license_path"] == format!("../licenses/{name}"),
            "unexpected license path"
        );
        if !verified.insert(hash) {
            continue;
        }
        let data = read_limited(&root.join("licenses").join(name), 4 << 20)?;
        ensure!(
            !data.is_empty() && hex_digest(&data) == hash,
            "license digest mismatch"
        );
    }
    Ok(())
}

impl Actor {
    fn read(&self, root: &Path, file: &str, cap: usize) -> Result<Vec<u8>> {
        let hash = self
            .sha256
            .get(file)
            .with_context(|| format!("missing digest for {file}"))?;
        let bytes = read_limited(&root.join(file), cap)?;
        ensure!(hex_digest(&bytes) == *hash, "SHA-256 mismatch for {file}");
        Ok(bytes)
    }

    fn source_actions(
        &self,
        root: &Path,
        proof: &serde_json::Value,
    ) -> Result<Option<expressions::Samples>> {
        if !self.sha256.contains_key(expressions::FILE) {
            return Ok(None);
        }
        let dna = proof["inputs"]["face"]["sha256"].as_str().context("missing source rig digest")?;
        let n = proof["parts"]["head.eom"]["vertices"].as_u64()
            .and_then(|x| usize::try_from(x).ok()).context("missing expression vertex count")?;
        let bytes = self.read(root, expressions::FILE, expressions::MAX_BYTES)?;
        let samples = expressions::Samples::decode(&bytes, dna, &self.sha256["head.eom"], n)?;
        Ok(Some(samples))
    }

    fn textures(&self, root: &Path) -> Result<(Atlas, HdHeadLayer)> {
        let n = 256 * 256 * 4;
        let maps = self.read(root, "crowd.rgba", n * 3)?;
        ensure!(maps.len() == n * 3, "invalid crowd atlas");
        let atlas = Atlas {
            res: 256,
            maps: std::array::from_fn(|i| maps[i * n..][..n].to_vec()),
            ..Default::default()
        };
        let hero = &self.hero;
        let bc = |file: &str, res: u32| -> Result<_> {
            let size = (0..res.trailing_zeros() - 1)
                .map(|i| ((res >> i) as usize).pow(2))
                .sum();
            let bytes = self.read(root, file, size)?;
            ensure!(bytes.len() == size, "incomplete BC mip chain in {file}");
            Ok(bytes)
        };
        let res = hero.res;
        let optional = |file: &str, side| {
            if self.sha256.contains_key(file) {
                bc(file, side)
            } else {
                Ok(Vec::new())
            }
        };
        let hd = HdHeadLayer {
            res,
            bc_levels: res.trailing_zeros() - 1,
            body_res: hero.body_res,
            head_albedo_bc3: bc("head.bc3", res)?,
            head_normal_bc5: bc("head.bc5", res)?,
            skin_aux_bc3: bc("skin.bc3", res)?,
            wrinkle_normal_bc5: if self.sha256.contains_key("motion.bc5") {
                bc("motion.bc5", res)?
            } else {
                Vec::new()
            },
            hair_albedo_bc3: optional("hair.bc3", res.min(2048))?,
            hair_aux_bc3: optional("hair_aux.bc3", res.min(2048))?,
            body_albedo_bc3: optional("body.bc3", hero.body_res)?,
            body_normal_bc5: optional("body.bc5", hero.body_res)?,
        };
        Ok((atlas, hd))
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            !self.name.is_empty()
                && self.name.len() <= 48
                && self
                    .name
                    .chars()
                    .all(|c| c.is_alphanumeric() || "-_ ".contains(c)),
            "invalid actor name"
        );
        ensure!(
            !self.source.trim().is_empty() && !self.license.trim().is_empty(),
            "missing source or license"
        );
        for name in collection::PARTS.into_iter().chain([
            "provenance.json","head.bc3","head.bc5","skin.bc3","crowd.rgba"
        ]) {
            ensure!(
                self.sha256.get(name).is_some_and(|hash| valid_sha256(hash)),
                "missing or invalid fitted part {name}"
            );
        }
        for name in self.sha256.keys() {
            let supported = match name.as_str() {
                "crowd.rgba" | "provenance.json" => true,
                part if collection::PARTS.contains(&part) => true,
                scalp::FILE | expressions::FILE | "head.bc3" | "head.bc5" | "skin.bc3"
                | "hair.bc3" | "hair_aux.bc3" | "body.bc3" | "body.bc5" | "motion.bc5" => true,
                _ => false,
            };
            ensure!(supported, "unsupported asset or orphaned HD map: {name}");
        }
        let hero = &self.hero;
        ensure!(
            self.male.is_none_or(|m| m == hero.male),
            "conflicting actor and HD stature"
        );
        ensure!(
            matches!(hero.res, 1024 | 2048 | 4096)
                && matches!(hero.body_res, 0 | 1024 | 2048 | 4096),
            "unsupported atlas resolution"
        );
        ensure!(
            hero.iris < 8 && hero.hair_rgb.iter().all(|v| (0.0..=1.0).contains(v)),
            "invalid palette"
        );
        ensure!(
            self.sha256.contains_key("body.bc3") == (hero.body_res > 0)
                && self.sha256.contains_key("body.bc5") == (hero.body_res > 0),
            "incomplete body maps"
        );
        ensure!(
            self.sha256.contains_key("hair.bc3") == self.sha256.contains_key("hair_aux.bc3"),
            "incomplete hair maps"
        );
        for [x, y, z, r] in hero.eyes {
            ensure!(
                x.abs() < 0.12
                    && (1.1..2.4).contains(&y)
                    && z.abs() < 0.3
                    && (0.008..0.021).contains(&r),
                "invalid eye sphere"
            );
        }
        let [x, y, z, height] = hero.head_center;
        ensure!(
            x.abs() < 0.15
                && (1.1..2.4).contains(&y)
                && z.abs() < 0.3
                && (0.14..0.34).contains(&height),
            "invalid head frame"
        );
        Ok(())
    }
}

/// Offline conversion used by the private cast cooker. The player only
/// verifies compressed layers and never needs source maps or a compressor.
pub fn cook_head_maps(dir: &Path) -> Result<()> {
    cook_maps(dir, false)
}

/// Opt in only for calibrated portrait skin. Body pages include iris,
/// cloth, and oral charts whose alpha is not uniformly roughness.
pub fn cook_portrait_maps(dir: &Path) -> Result<()> {
    cook_maps(dir, true)
}

fn cook_maps(dir: &Path, rough_mips: bool) -> Result<()> {
    use texpresso::Format::{Bc3, Bc5};
    let side = |file: &str| -> Result<u32> {
        let bytes = std::fs::metadata(dir.join(file))?.len();
        [1024u32, 2048, 4096]
            .into_iter()
            .find(|&n| u64::from(n).pow(2) * 4 == bytes)
            .ok_or_else(|| anyhow::anyhow!("{file} must be square 1024/2048/4096 RGBA8"))
    };
    let head = side("head_color.rgba")?;
    let mut inputs = vec![
        ("head_color.rgba", "head.bc3", Bc3, true, false, head),
        ("head_normal.rgba", "head.bc5", Bc5, false, true, head),
        ("head_skin.rgba", "skin.bc3", Bc3, false, false, head),
    ];
    if dir.join("body_color.rgba").try_exists()? || dir.join("body_normal.rgba").try_exists()? {
        let body = side("body_color.rgba")?;
        inputs.extend([
            ("body_color.rgba", "body.bc3", Bc3, true, false, body),
            ("body_normal.rgba", "body.bc5", Bc5, false, true, body),
        ]);
    }
    for &(file, _, _, _, _, expected) in &inputs {
        ensure!(side(file)? == expected, "{file} mismatched map size");
    }
    let linear: [f32; 256] = std::array::from_fn(|i| {
        let c = i as f32 / 255.;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    });
    let load = |source: &str, size: u32, srgb: bool| -> Result<Vec<[f32; 4]>> {
        let expected = size as usize * size as usize * 4;
        let bytes = read_limited(&dir.join(source), expected)?;
        ensure!(bytes.len() == expected, "{source} truncated");
        let pixels = bytes
            .chunks_exact(4)
            .map(|px| {
                std::array::from_fn(|i| {
                    if srgb && i < 3 {
                        linear[px[i] as usize]
                    } else {
                        px[i] as f32 / 255.
                    }
                })
            })
            .collect();
        Ok(pixels)
    };
    let mut maps = Vec::new();
    if rough_mips {
        // Finish both full-resolution linear plates before allocating albedo.
        let (n, s) = portrait_chains(
            load("head_normal.rgba", head, false)?,
            load("head_skin.rgba", head, false)?,
            head as usize,
        );
        maps.extend([("head.bc5", n), ("skin.bc3", s)]);
        inputs.retain(|item| !matches!(item.1, "head.bc5" | "skin.bc3"));
    }
    for (source, output, format, srgb, normal, size) in inputs {
        let pixels = load(source, size, srgb)?;
        maps.push((
            output,
            skeleton::compress_hd_chain(pixels, size, format, srgb, false, normal),
        ));
    }
    for (output, bytes) in maps {
        std::fs::write(dir.join(output), bytes)?;
    }
    Ok(())
}

/// Compress the prefiltered levels exactly once. Running the independent
/// box filter here would discard the surface variance at every lower mip.
fn compress_linear_mips(
    chain: Vec<Vec<[f32; 4]>>,
    mut side: usize,
    format: texpresso::Format,
) -> Vec<u8> {
    let mut out = Vec::new();
    for pixels in chain {
        debug_assert_eq!(pixels.len(), side * side);
        let bytes: Vec<_> = pixels
            .into_iter()
            .flat_map(|p| p.map(|c| (c.clamp(0., 1.) * 255. + 0.5) as u8))
            .collect();
        let offset = out.len();
        out.resize(offset + format.compressed_size(side, side), 0);
        let params = texpresso::Params {
            algorithm: texpresso::Algorithm::RangeFit,
            ..Default::default()
        };
        format.compress(&bytes, side, side, params, &mut out[offset..]);
        side /= 2;
    }
    out
}

/// Both plates are linear UNORM. BC5 stores tangent XY, with positive Z
/// reconstructed in the shared filter. Skin R is perceptual roughness.
/// GBA are scalar masks and distances and receive ordinary area filtering.
fn portrait_chains(normal: Vec<[f32; 4]>, skin: Vec<[f32; 4]>, side: usize) -> (Vec<u8>, Vec<u8>) {
    let (n, s) = eo_assets::cc0::mips_normal_and_rough(normal, skin, side, true);
    (
        compress_linear_mips(n, side, texpresso::Format::Bc5),
        compress_linear_mips(s, side, texpresso::Format::Bc3),
    )
}

#[test]
fn portrait_mips_broaden_roughness_once_and_preserve_skin_masks() {
    // Identical paired slopes in every 2x2 footprint. From level 1 on,
    // the mean normal is constant. Its variance must not be added twice.
    let normal = |slope: f32| {
        (0..256)
            .map(|i| {
                [
                    0.5 + if i % 2 == 0 { slope } else { -slope } * 0.5,
                    0.5,
                    1.,
                    1.,
                ]
            })
            .collect::<Vec<_>>()
    };
    let skin: Vec<_> = (0..256)
        .map(|i| {
            if i % 2 == 0 {
                [0.4, 0.6, 0., 0.2]
            } else {
                [0.4, 1., 1., 0.6]
            }
        })
        .collect();
    let (_, flat) = portrait_chains(normal(0.), skin.clone(), 16);
    let (n, scattered) = portrait_chains(normal(0.3), skin, 16);
    assert_eq!(n.len(), 256 + 64 + 16);
    assert_eq!(scattered.len(), n.len());
    assert_eq!(flat.len(), n.len());
    assert_eq!(flat[..256], scattered[..256]);
    let len = (1. - 0.3_f32.powi(2)).sqrt();
    let expected = (0.4_f32.powi(4) + 2. * (1. - len) / len).powf(0.25);
    for (side, offset) in [(8, 256), (4, 320)] {
        for (chain, rough) in [(&flat, 0.4), (&scattered, expected)] {
            let mut bytes = vec![0; side * side * 4];
            let data = &chain[offset..offset + side * side];
            texpresso::Format::Bc3.decompress(data, side, side, &mut bytes);
            for pixel in bytes.chunks_exact(4) {
                for (c, target) in pixel.iter().zip([rough, 0.8, 0.5, 0.4]) {
                    assert!(
                        (f32::from(*c) / 255. - target).abs() < 0.025,
                        "{pixel:?} {target}"
                    );
                }
            }
        }
    }
}

struct Mesh {
    tier: CookedTier,
    extra: Vec<HeroVertexExtra>,
    morphs: CookedMorphs,
}

// Marker 156 removes the analytical socket shadow close up. Accept it only
// with the authored m5 attenuation surface. The m7 wet margin is independent.
fn check_eye_overlay(mesh: &Mesh, declared: bool, hd_body: bool) -> Result<()> {
    let mut shell = 0;
    let mut globe = [0; 2];
    let mut legacy = false;
    for vertex in &mesh.extra {
        match vertex.attrs {
            [155, _, _, 0x75] => shell += 1,
            [156, _, _, role @ (0x54 | 0x55)] => globe[(role & 1) as usize] += 1,
            [_, _, _, 0x54 | 0x55] => legacy = true,
            _ => {}
        }
    }
    if !declared && shell == 0 && globe == [0, 0] {
        return Ok(());
    }
    ensure!(
        declared && hd_body && shell == 552 && globe.iter().all(|&n| n > 0) && !legacy,
        "expected paired HD eye occlusion and globe markers"
    );
    let mut triangles = 0;
    let mut margin = false;
    for face in mesh.tier.indices.chunks_exact(3) {
        let mut corners = 0;
        for &index in face {
            match mesh.extra[index as usize].attrs {
                [155, _, _, 0x75] => corners += 1,
                [153, _, _, 0x75] => margin = true,
                _ => {}
            }
        }
        if corners > 0 {
            ensure!(corners == 3 && !margin, "invalid eye overlay draw order");
            triangles += 1;
        }
    }
    ensure!(triangles == 980, "incomplete eye occlusion mesh");
    Ok(())
}

// The ordinary draw only sees the packed role and atlas. It cannot
// distinguish the transparent m5/m7 meshes from opaque role-5 irises.
// Split whole triangles before registering the ordinary draw. Vertex IDs,
// sparse deltas and the groom's ordered attachment prefix must stay fixed.
fn take_eye_overlay(
    tier: &mut CookedTier,
    extra: &[HeroVertexExtra],
    attachment_triangles: u32,
) -> Result<Vec<u32>> {
    let marker = |i: u32| match extra[i as usize].attrs {
        [k @ (153 | 155), _, _, 0x75] => Some(k),
        _ => None,
    };
    let mut overlay = Vec::new();
    let mut opaque = 0;
    for start in (0..tier.indices.len()).step_by(3) {
        let triangle = &tier.indices[start..start + 3];
        let first = marker(triangle[0]);
        ensure!(
            triangle[1..].iter().all(|&i| marker(i) == first),
            "mixed eye overlay triangle"
        );
        if first.is_some() {
            ensure!(
                start / 3 >= attachment_triangles as usize,
                "eye overlay inside groom attachment range"
            );
            overlay.extend_from_slice(triangle);
        } else {
            if opaque != start {
                tier.indices.copy_within(start..start + 3, opaque);
            }
            opaque += 3;
        }
    }
    tier.indices.truncate(opaque);
    Ok(overlay)
}

fn uint(s: &[u8]) -> u32 {
    u32::from_le_bytes(s[..4].try_into().unwrap())
}
fn float(s: &[u8]) -> f32 {
    f32::from_bits(uint(s))
}
fn xyz(s: &[u8]) -> Vec3 {
    Vec3::new(float(s), float(&s[4..]), float(&s[8..]))
}

fn uv(s: &[u8]) -> Result<[u16; 2]> {
    let v = [float(s), float(&s[4..])];
    ensure!(
        v.iter().all(|x| (0.0..=1.0).contains(x)),
        "UV outside the atlas"
    );
    Ok(v.map(|x| (x * 65535.0).round() as u16))
}

// Both versions are little-endian. Fixed-width fields keep them independent of the ABI
// and exclude executable plugins, external image URIs and foreign skeletons.
#[cfg(test)]
fn decode(bytes: &[u8]) -> Result<Mesh> {
    decode_mesh(bytes, false)
}

// Only the assembled collection path can prove that EOH2 came from the
// head slot. The byte layout is unchanged, including the 32-bit source key.
fn decode_mesh(bytes: &[u8], assembled: bool) -> Result<Mesh> {
    let eoh2 = assembled && bytes.starts_with(b"EOH2");
    ensure!(
        bytes.len() >= 16 && (eoh2 || bytes.starts_with(b"EOH1")),
        "bad MetaHuman header"
    );
    let n = uint(&bytes[4..]) as usize;
    let ni = uint(&bytes[8..]) as usize;
    let nd = uint(&bytes[12..]) as usize;
    ensure!(
        (3..=1_000_000).contains(&n) && (3..=6_000_000).contains(&ni) && ni % 3 == 0 && nd <= n * 8,
        "bad MetaHuman counts"
    );
    ensure!(
        bytes.len() == 16 + n * 52 + ni * 4 + nd * 32,
        "incorrect MetaHuman payload length"
    );
    let (verts, rest) = bytes[16..].split_at(n * 52);
    let (ix, deltas) = rest.split_at(ni * 4);
    let mut tier = CookedTier::default();
    let mut extra = Vec::with_capacity(n);
    let mut positions = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n);
    let mut uvs = Vec::with_capacity(n);
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    for (i, s) in verts.chunks_exact(52).enumerate() {
        let p = xyz(s);
        let normal = xyz(&s[12..]);
        ensure!(
            p.abs().max_element() <= 3.0
                && p.is_finite()
                && (normal.length_squared() - 1.0).abs() < 0.002,
            "bad position or unit normal at {i}"
        );
        let hd_uv = uv(&s[24..])?;
        let joints: [u8; 4] = s[40..44].try_into().unwrap();
        let weights: [u8; 4] = s[44..48].try_into().unwrap();
        ensure!(
            joints.iter().all(|&j| j < 55) && weights.iter().map(|&x| x as u16).sum::<u16>() == 255,
            "bad 55-joint binding at {i}"
        );
        let attrs = [s[48], s[49], s[50], s[51]];
        let role = u32::from(attrs[3] & 15);
        ensure!((1..=9).contains(&role), "bad surface role at {i}");
        tier.vertices.push(AgentVertex {
            pos: p.to_array(),
            normal: crate::vehicles::pack_normal(normal),
            uv: uv(&s[32..])?,
            joints,
            weights,
            tag: crate::tag_with_role(0, 0, role),
        });
        positions.push(p);
        normals.push(normal);
        uvs.push(hd_uv.map(|x| f32::from(x) / 65535.0));
        extra.push(HeroVertexExtra {
            attrs,
            hd_uv,
            ..Default::default()
        });
        lo = lo.min(p);
        hi = hi.max(p);
    }
    tier.min = lo.to_array();
    tier.max = hi.to_array();
    tier.indices = ix.chunks_exact(4).map(uint).collect();
    let (mut skin_faces, mut opposing) = (0usize, 0usize);
    for t in tier.indices.chunks_exact(3) {
        ensure!(t.iter().all(|&i| (i as usize) < n), "out-of-range triangle");
        let ids = [t[0] as usize, t[1] as usize, t[2] as usize];
        let [a, b, c] = ids.map(|i| positions[i].as_dvec3());
        let area = (b - a).cross(c - a);
        ensure!(area.length_squared() > 0.0, "collapsed 3D triangle");
        if assembled && ids.iter().all(|&i| extra[i].attrs[3] == 0x11) {
            // Skin is one-sided. A corner-indexed normal stream can have
            // the right length and only unit vectors, yet be permuted.
            let [i, j, k] = ids;
            let average = (normals[i] + normals[j] + normals[k]).as_dvec3();
            skin_faces += 1;
            opposing += usize::from(area.dot(average) < 0.);
        }
        ensure!(
            valid_chart(ids.map(|i| extra[i].hd_uv)),
            "degenerate HD triangle UV"
        );
        ensure!(
            valid_chart(ids.map(|i| tier.vertices[i].uv)),
            "degenerate crowd triangle UV"
        );
    }
    // Allow local creases around the mouth and lids. A field of reversed
    // normals signals a broken transfer, even with valid indices and UVs.
    ensure!(
        opposing * 50 <= skin_faces,
        "inconsistent facial normals on {opposing}/{skin_faces} triangles"
    );
    let mut per_vertex = vec![Vec::<crate::HeroMorphDelta>::new(); n];
    let mut has_corrective = false;
    for d in deltas.chunks_exact(32) {
        let i = uint(d) as usize;
        let shape = uint(&d[4..]);
        let dp = xyz(&d[8..]);
        let dn = xyz(&d[20..]);
        ensure!(
            i < n && per_vertex[i].len() < 16,
            "invalid expression index"
        );
        if shape >= crate::HERO_MORPH_COUNT as u32 {
            ensure!(
                eoh2 && match extra[i].attrs[3] {
                    0x11 => crate::morphs::is_corrective(shape),
                    0x87 => crate::morphs::is_blink_corrective(shape),
                    0x75 if matches!(extra[i].attrs[0], 153 | 155) => {
                        crate::morphs::is_blink_corrective(shape)
                    }
                    _ => false,
                },
                "invalid expression key {shape} at vertex {i}"
            );
            has_corrective = true;
        }
        ensure!(
            dp.length() < 0.1 && dn.length() <= 2.001,
            "invalid expression displacement"
        );
        ensure!(
            !per_vertex[i]
                .iter()
                .any(|d| d.shape_and_dx as u16 == shape as u16),
            "duplicate expression {shape} at vertex {i}"
        );
        per_vertex[i].push(pack_morph_delta(shape as u16, dp, dn));
    }
    ensure!(!eoh2 || has_corrective, "EOH2 head has no corrective");
    let morphs = finalize_morphs(per_vertex);
    let tangents = skeleton::compute_mikkt_tangents(&positions, &normals, &uvs, &tier.indices);
    for (i, e) in extra.iter_mut().enumerate() {
        e.tangent = tangents[i];
        e.morph_vertex = morphs.vertex_header[i];
    }
    Ok(Mesh {
        tier,
        extra,
        morphs,
    })
}

// Use the spatial scale of the first simplification pass to protect the
// rolled collar. Two vertices less than one cell apart always share a
// corner of their cells. Keep neck vertices where those corners coincide,
// including UV splits, without a pairwise search or changing skin weights.
fn lock_collar(src: &CookedTier, bottom: f32, top: f32, tolerance: f32) -> Vec<bool> {
    use glam::IVec3;
    use std::collections::HashSet;

    fn corners(cell: IVec3) -> impl Iterator<Item = IVec3> {
        (0..8).map(move |i| cell + IVec3::new(i & 1, (i >> 1) & 1, i >> 2))
    }

    let mut locked = vec![false; src.vertices.len()];
    let span = Vec3::from(src.max) - Vec3::from(src.min);
    let cell_size = span.max_element() * tolerance;
    if cell_size <= 0.0 {
        return locked;
    }
    let mut cloth = HashSet::new();
    let mut neck = Vec::new();
    for (index, v) in src.vertices.iter().enumerate() {
        if !(bottom..=top).contains(&v.pos[1]) {
            continue;
        }
        let cell = (Vec3::from(v.pos) / cell_size).floor().as_ivec3();
        match crate::vertex_role(v.tag) {
            crate::M_ROLE_FACE_SKIN => neck.push((index, cell)),
            crate::M_ROLE_CLOTH => cloth.extend(corners(cell)),
            _ => {}
        }
    }
    for (index, cell) in neck {
        locked[index] = corners(cell).any(|c| cloth.contains(&c));
    }
    locked
}

// Preserve seams through the first reduction. Subpixel brow and eyelash
// ribbons are replaced by the baked distant colour, not one-pixel streaks.
fn smaller(
    src: &CookedTier,
    budget: usize,
    tolerance: f32,
    extra: &[HeroVertexExtra],
    fitted: Option<(&fit::Fit, usize)>,
    sources: Option<&mut Vec<u32>>,
) -> Result<CookedTier> {
    reduce(src, budget, tolerance, extra, fitted, sources, None)
}

// A face UV island is an open fan along each split edge. In a closed
// fan every neighbour occurs twice. On a simple boundary only the two
// ends remain, regardless of winding. Retain both sides of the cut so
// the expression and neutral pose cover the same head texels.
fn lock_face_seams(indices: &[u32], extra: &[HeroVertexExtra], locked: &mut [bool]) {
    let mut ends = vec![0u32; extra.len()];
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]];
        if extra[a as usize].attrs[3] == 0x11 {
            ends[a as usize] ^= b ^ c;
            ends[b as usize] ^= c ^ a;
            ends[c as usize] ^= a ^ b;
        }
    }
    for (lock, pair) in locked.iter_mut().zip(ends) {
        *lock |= pair != 0;
    }
}

// The facing turns back under the collar on either side of the neck.
// Collapsing the top and underside together can bridge across the skin
// even with the neck itself locked. Preserve just the rolled side edges.
fn lock_collar_turn(
    src: &CookedTier,
    extra: &[HeroVertexExtra],
    bind: &[[f32; 3]],
    locked: &mut [bool],
) {
    use crate::pose_pool::{J_L_UARM, J_NECK, J_R_UARM};
    let width = (bind[J_L_UARM][0] - bind[J_R_UARM][0]).abs();
    if width <= 0. {
        return;
    }
    let neck = Vec3::from(bind[J_NECK]);
    for ((lock, v), e) in locked.iter_mut().zip(&src.vertices).zip(extra) {
        if !matches!(e.attrs, [127, _, _, 0x59]) || v.normal[1].unsigned_abs() <= 100 {
            continue;
        }
        let p = Vec3::from(v.pos) - neck;
        let x = p.x.abs() / width;
        *lock |= x > 0.20 && x < 0.29
            && p.y > 0.010 && p.y < 0.25 * width
            && p.z < 0.010 && p.z.abs() < 0.28 * width;
    }
}

#[test]
fn collar_turn_preserves_both_sides_without_locking_the_yoke() {
    let mut bind = [[0.; 3]; 55];
    bind[crate::pose_pool::J_NECK] = [0., 1.5, -0.01];
    bind[crate::pose_pool::J_L_UARM][0] = 0.2;
    bind[crate::pose_pool::J_R_UARM][0] = -0.2;
    let mut tier = CookedTier::default();
    for (x, y, z, slope) in [
        (0.09, 1.54, -0.03, 126),
        (-0.09, 1.54, -0.03, -126),
        (0.09, 1.54, -0.03, 50),
        (0.18, 1.54, -0.03, 126),
        (0.09, 1.49, -0.03, 126),
        (0.09, 1.54, 0.05, 126),
        (0.09, 1.54, -0.03, 126),
    ] {
        tier.vertices.push(AgentVertex {
            pos: [x, y, z],
            normal: [0, slope, 0, 0],
            ..Default::default()
        });
    }
    let mut extra = [HeroVertexExtra { attrs: [127, 0, 255, 0x59], ..Default::default() }; 7];
    extra[6].attrs[0] = 128;
    let mut locked = [false; 7];
    lock_collar_turn(&tier, &extra, &bind, &mut locked);
    assert_eq!(locked, [true, true, false, false, false, false, false]);
}

// The ear folds occupy two mirrored strips in the registered head chart.
// A small edge in the chart can cross the whole rim in space. Keep both
// samples across a sharp turn, irrespective of triangle order. The test
// uses the same signed unit normals as the packed vertex stream.
fn lock_ear_folds(
    src: &CookedTier, indices: &[u32], extra: &[HeroVertexExtra], locked: &mut [bool],
) {
    let ear = |i: usize| {
        let [u, v] = extra[i].hd_uv.map(|q| f32::from(q) / 65535.);
        extra[i].attrs[3] == 0x11
            && (0.084..0.173).contains(&u.min(1. - u))
            && (0.326..0.485).contains(&v)
    };
    let normal = |i: usize| Vec3::from_array([0, 1, 2].map(|k| f32::from(src.vertices[i].normal[k])));
    let threshold = 33_f32.to_radians().cos() * 127. * 127.;
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|j| tri[j] as usize);
        if !ear(a) && !ear(b) && !ear(c) {
            continue;
        }
        for (i, j) in [(a, b), (b, c), (c, a)] {
            if (ear(i) || ear(j)) && extra[i].attrs[3] == 0x11 && extra[j].attrs[3] == 0x11
                && normal(i).dot(normal(j)) < threshold
            {
                locked[i] = true;
                locked[j] = true;
            }
        }
    }
}

// A collapsed edge can stretch the downward-facing normal of a folded
// shirt hem over a much larger outward-facing panel. Keep the first ring
// around the turn in the live reduction, including the matching UV cuts.
fn lock_hem(src: &CookedTier, extra: &[HeroVertexExtra], pelvis: f32, locked: &mut [bool]) {
    let turn = |i: usize| {
        let v = &src.vertices[i];
        matches!(extra[i].attrs, [127, _, 120..=255, 0x59])
            && v.pos[1] < pelvis + 0.020
            && envelope::normal(v).y < -0.55
    };
    for tri in src.indices.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]].map(|i| i as usize);
        if ids.iter().all(|&i| matches!(extra[i].attrs, [127, _, _, 0x59]))
            && ids.iter().any(|&i| turn(i))
        {
            for i in ids {
                locked[i] = true;
            }
        }
    }
}

#[test]
fn portrait_hem_preserves_the_fold_without_locking_the_panel_or_shorts() {
    let mut src = CookedTier { indices: vec![0, 1, 2, 1, 2, 3, 3, 4, 5], ..Default::default() };
    let mut extra = Vec::new();
    for (i, y) in [0.99, 1., 1.01, 1.02, 1.02, 0.98].into_iter().enumerate() {
        let normal = if i == 0 || i == 5 { -Vec3::Y } else { Vec3::Z };
        src.vertices.push(AgentVertex {
            pos: [0., y, 0.],
            normal: crate::vehicles::pack_normal(normal),
            ..Default::default()
        });
        extra.push(HeroVertexExtra {
            attrs: [if i == 5 { 128 } else { 127 }, 70, 224, 0x59],
            ..Default::default()
        });
    }
    let mut locked = [false; 6];
    lock_hem(&src, &extra, 1., &mut locked);
    assert_eq!(locked, [true, true, true, false, false, false]);
}

// A fitted lid can move outside the geometric contact band. Use the
// packed motion actually applied to this head, in metres. Other controls
// need no new vertex attributes or per-frame work.
fn moving_lid(morphs: &CookedMorphs, row: u32) -> bool {
    use crate::morphs::{AK_EYE_BLINK_L, AK_EYE_BLINK_R, unpack_morph_delta};
    let Some(h) = morphs.headers.get(row as usize) else {
        return false;
    };
    let start = h.delta_offset as usize;
    let mut blink = Vec3::ZERO;
    for &d in &morphs.deltas[start..start + h.delta_count as usize] {
        if matches!((d.shape_and_dx & 0xffff) as usize, AK_EYE_BLINK_L | AK_EYE_BLINK_R) {
            blink += unpack_morph_delta(d).1;
        }
    }
    blink.length_squared() > 0.0035_f32.powi(2)
}

fn reduce(
    src: &CookedTier,
    budget: usize,
    tolerance: f32,
    extra: &[HeroVertexExtra],
    fitted: Option<(&fit::Fit, usize)>,
    sources: Option<&mut Vec<u32>>,
    portrait: Option<(&Hero, Vec3, Option<Vec3>, &CookedMorphs)>,
) -> Result<CookedTier> {
    ensure!(
        extra.is_empty() || extra.len() == src.vertices.len(),
        "mismatched groom attributes"
    );
    // Only the first reduction sees extras. Its triangles were validated
    // by decode_mesh for finite positions and nonzero area. Require a whole
    // indexed density face after the overlay split before dropping fibres.
    let has_density = !extra.is_empty() && src.indices.chunks_exact(3).any(|tri| {
        tri.iter().all(|&i| {
            let attrs = extra[i as usize].attrs;
            attrs[0] == 0xfd
                && matches!(attrs[3], 0x06 | 0x16)
                && crate::vertex_role(src.vertices[i as usize].tag) == crate::M_ROLE_HAIR
        })
    });
    let mut indices = Vec::new();
    for tri in src.indices.chunks_exact(3) {
        let role = crate::vertex_role(src.vertices[tri[0] as usize].tag);
        if portrait.is_some() {
            // Select whole ribbons by the authored stable strand id. Preserve
            // the curl mass, eye shells, eyes and mouth for live expressions.
            let attrs = extra[tri[0] as usize].attrs;
            let stride = match (role, attrs[0], attrs[3]) {
                (crate::M_ROLE_HAIR, crate::HERO_GROOM_FLYAWAY, 0x86) if has_density => 9,
                (crate::M_ROLE_BROW_LASH, _, 0x87) => 3,
                _ => 1,
            };
            if attrs[2] % stride == 0 {
                indices.extend_from_slice(tri);
            }
            continue;
        }
        // Remove the close-only fluid meniscus before simplifying.
        if extra.get(tri[0] as usize).is_some_and(|v| v.attrs[3] == 0x75)
            || role == crate::M_ROLE_BROW_LASH
            || role == crate::M_ROLE_TEETH
        {
            continue;
        }
        if has_density
            && role == crate::M_ROLE_HAIR
            && tri.iter().all(|&i| {
                let attrs = extra[i as usize].attrs;
                attrs[3] & crate::HERO_ATTR_MICRO_GROOM != 0
                    && attrs[0] == crate::HERO_GROOM_FLYAWAY
            })
        {
            continue;
        }
        indices.extend_from_slice(tri);
    }
    // The face chart extends below the neckline. Preserve the neck near
    // cloth at LOD1, then retain its first triangle ring and both fitted
    // surfaces for the more aggressive distant reductions.
    let mut locked = if let Some((fit, level)) = fitted {
        use crate::pose_pool::{J_HEAD, J_L_FOOT, J_NECK, J_R_FOOT, J_SPINE2};
        let top = (fit.rest.bind[J_NECK][1] + fit.rest.bind[J_HEAD][1]) * 0.5;
        if level == 1 {
            let mut fixed = lock_collar(src, fit.rest.bind[J_SPINE2][1], top, tolerance);
            // Ground contact is solved from the original ankle/toe-weighted
            // shoe surface. Keep its indexed geometry through every LOD;
            // removing a tread can make the planted shoe float on cutover.
            for (i, (lock, v)) in fixed.iter_mut().zip(&src.vertices).enumerate() {
                if crate::vertex_role(v.tag) != crate::M_ROLE_CLOTH {
                    continue;
                }
                *lock |= [J_L_FOOT, J_R_FOOT].into_iter().any(|ankle| {
                    // The top two rings of an authored shoe also follow the
                    // calf as it flexes. Retain the same opening at cutover.
                    let rim = fit.rest.is_authored() && extra.get(i).is_some_and(|e| e.attrs[3] == 9)
                        && usize::from(v.joints[0]) == ankle
                        && usize::from(v.joints[1]) == ankle - 1;
                    rim || v.joints.into_iter().zip(v.weights).all(|(joint, weight)| {
                        weight == 0 || (ankle..=ankle + 1).contains(&usize::from(joint))
                    })
                });
            }
            fixed
        } else {
            let neckline = |v: &AgentVertex| {
                crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN && v.pos[1] <= top
            };
            let mut fixed: Vec<_> = src
                .vertices
                .iter()
                .map(|v| {
                    matches!(
                        crate::vertex_role(v.tag),
                        crate::M_ROLE_BODY_SKIN | crate::M_ROLE_CLOTH
                    )
                })
                .collect();
            // Lock the first ring outside the cut as well. Otherwise an
            // edge above the collar can collapse onto its fixed boundary.
            for tri in indices.chunks_exact(3) {
                if tri.iter().any(|&i| neckline(&src.vertices[i as usize])) {
                    for &i in tri {
                        fixed[i as usize] = true;
                    }
                }
            }
            fixed
        }
    } else {
        vec![false; src.vertices.len()]
    };
    if let Some((hero, offset, shoulder, morphs)) = portrait {
        lock_face_seams(&indices, extra, &mut locked);
        lock_ear_folds(src, &indices, extra, &mut locked);
        if let Some((fit, 1)) = fitted && fit.rest.is_authored() {
            lock_hem(src, extra, fit.rest.bind[crate::pose_pool::J_PELVIS][1], &mut locked);
            lock_collar_turn(src, extra, &fit.rest.bind, &mut locked);
        }
        if let Some(shoulder) = shoulder {
            garment::lock_yoke(src, shoulder, &mut locked);
        }
        let face = actions::FaceFrame::new(hero, offset);
        for ((lock, ex), vertex) in locked.iter_mut().zip(extra).zip(&src.vertices) {
            // Simplifying lids independently of globes opens gaps during
            // blinks. Keep the eye surfaces and selected fibre paths intact.
            *lock |= matches!(ex.attrs[3], 0x54 | 0x55 | 0x75 | 0x86 | 0x87)
                || (ex.attrs[3] == 0x11
                    && (face.is_some_and(|f| f.contact(vertex.pos))
                        || moving_lid(morphs, ex.morph_vertex)));
        }
    }
    let portrait_chart = portrait.map(|_| extra);
    people_lod::simplify(src, &indices, &locked, (budget, tolerance), sources, portrait_chart)
}

// Builder installs sparse ranges consecutively. Only look back into the
// first appearance of this same fitted target. Compare complete packed rows
// before sharing, so a different sleeve or neckline keeps its own deltas.
#[derive(Clone, Copy)]
struct MorphBlock {
    header: usize,
    rows: usize,
    delta: usize,
}

fn reuse_morph_prefix(lib: &mut Library, first: MorphBlock, next: MorphBlock, base_vertex: usize) {
    let mut rows = 0;
    let mut deltas = 0;
    for i in 0..first.rows.min(next.rows) {
        let a = lib.morph_headers[first.header + i];
        let b = lib.morph_headers[next.header + i];
        let count = a.delta_count as usize;
        if a.delta_count != b.delta_count
            || a.delta_offset as usize != first.delta + deltas
            || b.delta_offset as usize != next.delta + deltas
            || lib.morph_deltas[first.delta + deltas..first.delta + deltas + count]
                != lib.morph_deltas[next.delta + deltas..next.delta + deltas + count]
        {
            break;
        }
        rows += 1;
        deltas += count;
    }
    if rows == 0 {
        return;
    }
    for extra in &mut lib.hero_extra[base_vertex..] {
        if extra.morph_vertex != u32::MAX {
            let row = extra.morph_vertex as usize - next.header;
            extra.morph_vertex = if row < rows {
                (first.header + row) as u32
            } else {
                (next.header + row - rows) as u32
            };
        }
    }
    lib.morph_headers.drain(next.header..next.header + rows);
    lib.morph_deltas.drain(next.delta..next.delta + deltas);
    for h in &mut lib.morph_headers[next.header..] {
        h.delta_offset -= deltas as u32;
    }
}

fn check_bind(pivots: &[[f32; 3]], bind: &[[f32; 3]]) -> Result<()> {
    ensure!(
        pivots.len() == 55 && bind.len() == 55,
        "MetaHumans require the original 55-joint rig"
    );
    for (i, (a, b)) in pivots.iter().zip(bind).enumerate() {
        ensure!(
            Vec3::from(*a).distance(Vec3::from(*b)) <= 0.00001,
            "joint {i} does not match the Earth Online bind"
        );
    }
    Ok(())
}

impl Library {
    /// Install the licensed portrait without registering it as an avatar,
    /// wardrobe family or simulation participant. Only the feed assigns it.
    pub fn with_metahuman_actor(self, root: &Path) -> Result<Self> {
        self.with_local_portrait(root, None, false)
    }

    /// Install a matching source-rest overlay without replacing an avatar,
    /// editing the generator cache or weakening the original bind check.
    pub fn with_metahuman_fit(self, root: &Path, profile: &Path) -> Result<Self> {
        self.with_local_portrait(root, Some(profile), false)
    }

    /// Apply the optional expression extension after checking the pinned source.
    /// Without a compatible rig, use the original channels unchanged.
    pub fn with_local_portrait(self, root: &Path, profile: Option<&Path>, detail: bool) -> Result<Self> {
        self.assemble_local(root, LocalCast::Single, profile, detail, crate::PortraitHair::Source.into(), None)
    }

    /// Install one verified look per head. A measured rest profile belongs to
    /// exactly one actor. Apply each cut before generating any reduced tiers.
    pub fn with_styled_portrait(
        self,
        root: &Path,
        profile: Option<&Path>,
        detail: bool,
        style: impl Into<PortraitStyle>,
    ) -> Result<Self> {
        self.with_portrait_build(root, profile, detail, style.into(), None)
    }

    /// Build the optional portrait on the fitted rest pose. The imported
    /// source, attachments and actor's joint order remain unchanged.
    pub fn with_portrait_build(
        self,
        root: &Path,
        profile: Option<&Path>,
        detail: bool,
        style: PortraitStyle,
        build: Option<crate::humans::Build>,
    ) -> Result<Self> {
        let build = build.map(crate::humans::Build::checked).transpose()?;
        self.assemble_local(root, LocalCast::Styled, profile, detail, style, build)
    }

    /// Mount the verified resident meshes after the optional portrait.
    pub fn with_local_crowd(
        self,
        root: &Path,
        hair: crate::PortraitHair,
        detail: bool,
        seed: Option<u64>,
    ) -> Result<Self> {
        self.assemble_local(root, LocalCast::Residents(seed), None, detail, hair.into(), None)
    }

    /// Assemble complementary garments, fits and grooms while sharing
    /// the verified source maps and the existing motion palette.
    pub fn with_resident_profiles(
        self,
        root: &Path,
        hair: crate::PortraitHair,
        seed: u64,
    ) -> Result<Self> {
        self.assemble_local(root, LocalCast::Profiles(seed), None, true, hair.into(), None)
    }

    /// Install after cache load. Consuming self prevents observing a partial cast.
    fn assemble_local(
        mut self,
        root: &Path,
        mode: LocalCast,
        profile: Option<&Path>,
        detail: bool,
        style: PortraitStyle,
        lead_build: Option<crate::humans::Build>,
    ) -> Result<Self> {
        ensure!((0.0..=1.0).contains(&style.contour), "invalid portrait contour");
        ensure!((0.5..=1.0).contains(&style.brow_width), "invalid portrait brow width");
        let hair = style.hair;
        let manifest = read_limited(&root.join("cast.json"), 256 << 10)?;
        let cast: Cast = serde_json::from_slice(&manifest).context("MetaHuman cast.json")?;
        let targets = cast.actors.len();
        ensure!(
            (cast.version == 1 || (cast.version == 2 && mode == LocalCast::Styled))
                && (1..=MAX_NAMED_ACTORS).contains(&targets),
            "invalid cast version or actor count"
        );
        let portraits = matches!(mode, LocalCast::Single | LocalCast::Styled);
        validate_layers(&cast.actors)?;
        let paired_outfits = matches!(mode, LocalCast::Profiles(_));
        let wardrobe = match mode {
            LocalCast::Residents(seed) => Some(seed),
            LocalCast::Profiles(seed) => Some(Some(seed)),
            _ => None,
        };
        let residents = wardrobe.is_some();
        let mut assembly = cast.collection.build(&cast.actors)?;
        if let Some(seed) = wardrobe {
            ensure!(
                cast.actors.iter().all(|a| {
                    a.hero.res == 1024 && a.hero.body_res == 0
                }),
                "a local crowd requires 1K fitted heads with the shared body atlas"
            );
            let registry = &mut assembly;
            if let LocalCast::Profiles(key) = mode {
                registry.paired_outfits(key);
            } else {
                registry.one_per_head(seed);
            }
        }
        let count = assembly.len();
        if portraits {
            cast.validate_portraits(&assembly, mode, profile.is_some())?;
        }
        ensure!(
            (1..=32).contains(&count),
            "expected 1..=32 assembled instances"
        );
        ensure!(
            assembly.targets() == targets,
            "collection target count mismatch"
        );
        ensure!(
            (residents || self.meta.metahuman_actor.is_none())
            && self.meta.metahuman_crowd.is_none()
            && (self.hd_heads.is_empty() || (residents && self.meta.metahuman_actor.is_some())),
            "a conflicting MetaHuman library is already loaded"
        );
        let first_pool = self.meta.people_models.len();
        ensure!(
            self.meta.family_heights.len() == first_pool
                && self.meta.builds.len() == first_pool
                && self.meta.motion.person_group.len() == first_pool,
            "inconsistent MetaHuman pool"
        );
        if self.meta.motion.group_bind.is_empty() {
            self.meta.reference_palette = (self.bones.len()/3) as u32;
            let vehicle = self.meta.vehicle_poses;
            crate::humans::bake(&mut self, vehicle);
        }
        if self.meta.atlas_res == 0 {
            self.meta.atlas_res = 256;
        }
        ensure!(self.meta.atlas_res == 256, "incompatible body atlas size");
        self.generator.get_or_insert_with(|| crate::wardrobe::Generator::new(wardrobe.flatten().unwrap_or(42)));
        ensure!(
            self.meshes.len() + count * 4 <= super::MAX_MESHES,
            "insufficient agent mesh slots for {count} actors"
        );
        // Reserve all four crowd tiers first. Keep the singleton's fallback
        // when there is no spare live mesh, uniformly across a larger cast.
        let live_slots = self.meshes.len() + count * 5 <= super::MAX_MESHES;
        if detail && !live_slots {
            eprintln!("Portrait detail disabled: insufficient live mesh slots for {count} actors");
        }
        let detail = detail && live_slots;
        let group = 0;
        let palette = self.meta.reference_palette;
        check_bind(
            &cast.pivots,
            self.meta
                .motion
                .group_bind
                .get(group as usize)
                .context("missing group bind")?,
        )?;
        let mut builder = Builder {
            lib: self,
            mat_ids: Default::default(),
        };
        let mut installed = Installed {
            manifest_sha256: hex_digest(&manifest),
            first_pool,
            ..Default::default()
        };
        // Load each target once. Every assembled variant references the same
        // atlas, material table, and HD layer, including across distant LODs.
        installed.tiled_heads = residents && builder.lib.meta.metahuman_actor.is_some();
        let page = installed.tiled_heads.then(|| {
            let index = builder.lib.hd_heads.len();
            builder.lib.hd_heads.push(HdHeadLayer::default());
            index
        });
        let detail_source = page.map(|_| head_page::DetailSource::read(&builder.lib)).transpose()?;
        // The existing portrait opt-in permits sharing the measured chart.
        // Resolve once, before the resident layers can become donors.
        let surface_donor = detail_source.as_ref().filter(|_| detail)
            .and_then(|_| atlas_transfer::Donor::read(&builder.lib));
        let mut shared = Vec::with_capacity(targets);
        let mut samples = Vec::with_capacity(targets);
        let ensemble = if cast.version == 2 {
            let dir = profile.context("missing fitted cast index")?;
            let index = fit::Ensemble::read(dir, &installed.manifest_sha256, targets)?;
            installed.fit_sha256 = Some(index.digest.clone());
            Some(index)
        } else {
            None
        };
        let mut fits = Vec::with_capacity(targets);
        let mut identities = BTreeSet::new();
        for (slot, actor) in cast.actors.iter().enumerate() {
            ensure!(
                !cast.actors[..slot].iter().any(|a| a.name == actor.name),
                "duplicate actor name"
            );
            let cast_root = root;
            let root = root.join((slot + 1).to_string());
            let provenance: serde_json::Value =
                serde_json::from_slice(&actor.read(&root, "provenance.json", 4 << 20)?)?;
            ensure!(
                provenance.as_object().is_some_and(|m| !m.is_empty()),
                "empty source record"
            );
            verify_collection_record(actor, &provenance)?;
            cast.collection.verify_fit(slot, &provenance["styles"])?;
            verify_licenses(cast_root, &provenance)?;
            let face = FaceKey::read(&provenance);
            ensure!(
                provenance["inputs"].get("identity").is_none() || face.is_some(),
                "invalid fitted identity for {}", actor.name
            );
            ensure!(
                face.is_none() || !installed.faces.contains(&face),
                "duplicate fitted face in the same collection"
            );
            verify_portrait_identity(&provenance, &mut identities)
                .with_context(|| format!("checking {}", actor.name))?;
            let dna = provenance["inputs"]["face"]["sha256"].as_str()
                .filter(|s| valid_sha256(s)).context("missing source head digest")?;
            let male = Some(actor.hero.male);
            installed.origins.push(HeadOrigin::new(dna, face.as_ref(), male));
            installed.faces.push(face);
            let mut fit = None;
            if let Some(dir) = profile {
                let row = if let Some(index) = &ensemble {
                    index.load(dir, slot, &installed.manifest_sha256, &cast.pivots, &provenance)?
                } else {
                    ensure!(portraits && count == 1 && slot == 0, "fit requires one actor");
                    let row = fit::Fit::read(dir, &installed.manifest_sha256, &cast.pivots, &provenance)?;
                    installed.fit_sha256 = Some(row.digest.clone());
                    row
                };
                if row.rest.is_authored() {
                    let hero = &actor.hero;
                    for (eye, pivot) in hero.eyes.iter().zip(&row.rest.bind[7..9]) {
                        ensure!(
                            Vec3::from_slice(eye).distance(Vec3::from(*pivot)) < 0.0001,
                            "authored eye is off its rotation centre"
                        );
                    }
                }
                fit = Some(row);
            } else {
                ensure!(
                    provenance["inputs"].get("authored_rest").is_none(),
                    "authored actor requires its matching --metahuman-fit"
                );
            }
            fits.push(fit);
            let groom = scalp::read(actor, &root, &provenance)?.map(|groom| {
                let id = builder.lib.strand_grooms.len();
                builder.lib.strand_grooms.push(groom);
                id
            });
            samples.push(actor.source_actions(&root, &provenance)?);
            let (atlas, head) = actor.textures(&root)?;
            let layer = builder.lib.atlases.len() as i32;
            builder.lib.atlases.push(atlas);
            let hd_head_layer = if let Some(index) = page {
                head_page::insert(&mut builder.lib.hd_heads[index], &head, slot)?;
                index as u32
            } else {
                let index = builder.lib.hd_heads.len() as u32;
                builder.lib.hd_heads.push(head);
                index
            };
            // Share the atlas but expose the existing material role to the crowd
            // pass, so imported UVs never pick up another mesh's lip or eye mask.
            let materials: [u32; 9] = std::array::from_fn(|index| {
                builder.material(&AgentMaterial {
                    base: [1.0; 4],
                    params: [1.0, 0.0, 1.0, 0.0],
                    layer,
                    flags: mode.material_flags(index as u32 + 1),
                    ..Default::default()
                })
            });
            let eye_overlay = provenance["inputs"]["eye_occlusion"]["mesh"] == "eyeshell_lod0_mesh";
            let inputs = &provenance["inputs"];
            let optical_source = eye_overlay && inputs["portrait"]["crowd_maps"] == true
                && inputs["portrait"]["eyes"].as_str().is_some_and(|s| !s.trim().is_empty())
                && ["T_Iris001_01_D", "T_Iris_A_N", "T_EyeSclera_D", "T_EyeSclera_N"]
                    .iter().all(|&name| {
                        inputs[name]["decoded_rgba_sha256"].as_str().is_some_and(valid_sha256)
                    });
            shared.push((materials, hd_head_layer, groom, eye_overlay, optical_source));
        }
        let mut first_morphs = vec![None; targets];
        for slot in 0..count {
            let target = assembly.target(slot);
            let actor = cast
                .actors
                .get(target)
                .context("invalid collection target")?;
            let name = assembly.name(slot);
            ensure!(
                !name.is_empty() && !installed.names.iter().any(|n| n == name),
                "duplicate or empty appearance"
            );
            let (mut materials, hd_head_layer, groom, eye_overlay, optical_source) = shared[target];
            let mut fit = fits[target].take();
            ensure!(fit.is_some() == profile.is_some(), "missing or reused portrait fit");
            let hair = match (&ensemble, hair) {
                (Some(index), crate::PortraitHair::Source) => index.hair(target),
                _ => hair,
            };
            let mut lod1_sources = None;
            let mut reduced_trace = None;
            let root = root.join((target + 1).to_string());
            let hero = &actor.hero;
            let alternate = paired_outfits && slot >= targets;
            // Key profiles by the verified face identity. Reordering outfits
            // or installing further looks must not change anyone already cast.
            let build = if !detail {
                None
            } else if residents {
                installed.faces[target].as_ref().zip(wardrobe.flatten()).map(|(key, seed)| {
                    // Derive each rest profile from the verified identity. A pack
                    // reorder or missing portrait cannot change an existing body.
                    let index = key.identity.saturating_sub(1) % 23;
                    let index = 1 + ((index + if alternate { 9 } else { 0 }) % 23) as usize;
                    crate::humans::Build::seeded(seed, index)
                })
            } else if slot == 0 && fit.is_some() && eye_overlay {
                lead_build
            } else {
                None
            };
            let face = installed.faces[target].as_ref();
            let hair_index = hair_index(face, target);
            let cut = match (alternate, build, face) {
                (true, Some(profile), Some(key)) => profile_cut(hair, key.identity.wrapping_add(5), profile),
                _ => portrait_cut(hair, hair_index),
            };
            let replace_hair = residents && cut != crate::PortraitHair::Source;
            let (mut mesh, mut knees) = assembly.decode(slot, actor, &root, fit.as_ref(), replace_hair, samples[target].as_ref())?;
            check_eye_overlay(&mesh, eye_overlay, hero.body_res > 0)?;
            let lips = lips::identify(&mesh, &installed.origins[target].dna)
                .with_context(|| format!("registering the lip region for {name}"))?;
            // The first appearance owns the atlas, including alternate
            // outfits. Verify the unmodified chart before any fitted edits.
            if slot == target && let Some(donor) = &surface_donor {
                let layer = builder.lib.materials[materials[0] as usize].layer as usize;
                if let Some(pixels) = donor.restore(
                    &mut builder.lib, &installed.origins[target].dna, layer, &mesh,
                ) {
                    eprintln!("MetaHuman portrait surface: {name}, {pixels} registered atlas texels");
                }
            }
            let mut shoulder = None;
            let mut chest = None;
            let mut brow_width = style.brow_width;
            let hd_head_layer = if residents {
                garment::fit(&mut mesh, &cast.pivots);
                if let Some(Some(seed)) = wardrobe
                    && let Some(key) = &installed.faces[target]
                {
                    shoulder = Some(Vec3::from(cast.pivots[crate::pose_pool::J_L_UARM]));
                    let seed = if alternate { crate::wardrobe::splitmix64(seed ^ 0x1319_8a2e_0370_7344) } else { seed };
                    garment::fit_build(&mut mesh, &cast.pivots, key, seed);
                    brow_width = proportions::fit(&mut mesh, hero, key, seed);
                }
                if let Some(profile) = &build {
                    shoulder = Some(Vec3::from(cast.pivots[crate::pose_pool::J_L_UARM]));
                    garment::fit_profile(&mut mesh, &cast.pivots, profile);
                }
                if let Some(source) = &detail_source {
                    source.apply(&mut mesh, &mut materials, hd_head_layer)
                        .with_context(|| format!("pairing optical charts for {name}"))?
                } else {
                    hd_head_layer
                }
            } else {
                hd_head_layer
            };
            if let Some(id) = groom {
                if let Some(fit) = &fit {
                    let g = &mut builder.lib.strand_grooms[id];
                    g.aabb_min = (Vec3::from(g.aabb_min) + fit.rest.head_offset).to_array();
                    g.aabb_max = (Vec3::from(g.aabb_max) + fit.rest.head_offset).to_array();
                }
                scalp::check_attachment(&mesh, &builder.lib.strand_grooms[id])?;
            }
            let source_deltas = mesh.morphs.deltas.len();
            let locks = if cut != crate::PortraitHair::Source {
                if residents {
                    ensure!(groom.is_none(), "unexpected measured scalp in background collection");
                    Some(haircut::bind_crowd(&mut mesh, hero, cut, hair_index)?)
                } else {
                    let id = groom.context("missing scalp for the selected cut")?;
                    Some(haircut::bind(&mut mesh, &mut builder.lib.strand_grooms[id], cut, hair_index)?)
                }
            } else {
                None
            };
            // A resident uses the globe chart instead of a separate wet shell.
            // Its native jaw actions and pose can still share the portrait rig.
            let detail = detail && (eye_overlay || residents);
            let paired = residents && detail && !eye_overlay
                && hd_head_layer != u32::MAX && hd_head_layer >> 16 != 0;
            let mut portrait = Portrait { hair: cut, build, ..Default::default() };
            if detail {
                let offset = fit.as_ref().map_or(Vec3::ZERO, |f| f.rest.head_offset);
                if style.contour > 0. {
                    proportions::soften(&mut mesh, hero, offset, style.contour);
                }
                if let Some(profile) = build {
                    proportions::fit_profile(&mut mesh, hero, offset, profile);
                }
                let source = samples[target].as_ref();
                portrait.speech_rig = actions::add_actions(&mut mesh, hero, offset, source)?;
                ensure!(source.is_none() || portrait.speech_rig, "incompatible sampled portrait");
                if paired || eye_overlay {
                    lashes::upper(&mut mesh, hero);
                }
                root_shadow::bake(&mut mesh, brow_width);
                envelope::hinges(&mut mesh, fit.as_ref().map(|f| f.rest.bind.as_slice()));
                if let Some(fitted) = &fit {
                    envelope::footwear(&mut mesh);
                    laces::fit(&mut mesh, &fitted.rest.bind);
                    if fitted.rest.is_authored() {
                        chest = garment::portrait(&mut mesh, &fitted.rest.bind);
                    } else {
                        envelope::garment(&mut mesh);
                    }
                    if let Some(profile) = &build {
                        envelope::fit_profile(&mut mesh, profile, &fitted.rest.bind);
                        envelope::hinges(&mut mesh, Some(&fitted.rest.bind));
                    }
                    lining::fit(&mut mesh, &fitted.rest.bind);
                    if fitted.rest.is_authored() {
                        lining::anchor_collar(&mut mesh.tier.vertices, &mesh.extra, &fitted.rest.bind);
                    }
                }
                if let Some(id) = groom {
                    if cut == crate::PortraitHair::Source {
                        envelope::curls(&mut mesh);
                    }
                    let existing = builder.lib.hd_heads.iter().find_map(|h| {
                        if h.hair_aux_bc3.is_empty() { return None }
                        (8..=11).map(|n| 1usize << n)
                            .find(|&s| (s*s..2*s*s).contains(&h.hair_aux_bc3.len()))
                    });
                    let layer = &mut builder.lib.hd_heads[hd_head_layer as usize];
                    if layer.hair_aux_bc3.is_empty()
                        && let Some(baked) = groom_map::bake(&mut mesh, &builder.lib.strand_grooms[id], existing.unwrap_or(1024))
                    {
                        layer.hair_aux_bc3 = baked;
                        if cut == crate::PortraitHair::Source {
                            groom_map::compact(&mut mesh, builder.lib.strand_grooms[id].attach_tri_count);
                        }
                    }
                }
            }
            // Keep the baked scalp chart and all source attachments. The lob
            // covers the original curls, except where their shell crosses it.
            if cut == crate::PortraitHair::Lob && let Some(locks) = &locks {
                locks.seat_lob_shell(&mut mesh);
            }
            let near = if detail {
                let offset = fit.as_ref().map_or(Vec3::ZERO, |f| f.rest.head_offset);
                let mut sources = Vec::new();
                let target = if residents { 24_000 } else { 40_000 };
                let budget = locks.as_ref().map_or(target, |b| b.body_budget(0, target));
                let mut tier = reduce(&mesh.tier, budget, 0.0012, &mesh.extra,
                    fit.as_ref().map(|f| (f, 1)), Some(&mut sources), Some((hero, offset, shoulder, &mesh.morphs)))?;
                let extra: Vec<_> = sources.iter().map(|&i| mesh.extra[i as usize]).collect();
                if let Some(fitted) = fit.as_ref().filter(|f| f.rest.is_authored()) {
                    knee_lod::improve(&mut tier, &extra, &fitted.rest.bind, hero.body_res);
                }
                let shell = take_eye_overlay(&mut tier, &extra, 0)?;
                if let Some(locks) = &locks {
                    locks.reduced(&mut tier, 0, Some(&mut sources));
                }
                Some((tier, sources, shell))
            } else { None };
            // The ordinary distance tiers inherit the finished hem from
            // their source. Keep the original lining depth for the live
            // mesh, which measures clearance against its own outer panel.
            let mut inner = BTreeMap::new();
            let tailor = detail && fit.as_ref().is_some_and(|f| f.rest.is_authored());
            if tailor {
                garment::settle_hem(&mut mesh.tier.vertices, &mesh.extra, &mesh.tier.indices,
                    |i, z| { inner.insert(i, z); });
            }
            let body_vertices = mesh.tier.vertices.len();
            if let Some(locks) = &locks {
                locks.full(&mut mesh);
            }
            // The live reduction already owns its full 24k budget. Add
            // the paired resident lashes only to the full portrait.
            let lash_indices = if paired
                && let Some(key) = &installed.faces[target]
            {
                lashes::add(&mut mesh, hero, key)
            } else {
                0
            };
            // The anatomical role lives on the ordinary mesh. Preserve
            // the continuous HD face chart in the extra attributes.
            for i in lips {
                let v = &mut mesh.tier.vertices[i as usize];
                ensure!(crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN,
                    "lip surface changed during fitting");
                v.tag = crate::tag_with_role(0, 0, crate::M_ROLE_LIPS);
            }
            let mut lod = mesh.tier;
            let attachment = groom.map_or(0, |id| builder.lib.strand_grooms[id].attach_tri_count);
            let overlay = take_eye_overlay(&mut lod, &mesh.extra, attachment)?;
            let mut body_len = (
                body_vertices,
                lod.indices.len() - locks.as_ref().map_or(0, haircut::Bound::index_count) - lash_indices
            );
            let vertex_count = lod.vertices.len() as u32;
            let lo = Vec3::from(lod.min);
            let hi = Vec3::from(lod.max);
            // The hat and hair affect culling but never the resident's
            // stature. For collections, use the shared crown and shoe sole
            // regardless of the order in which looks are registered.
            let stature = {
                let mut crown = f32::NEG_INFINITY;
                let mut sole = f32::INFINITY;
                for vertex in &lod.vertices {
                    match crate::vertex_role(vertex.tag) {
                        crate::M_ROLE_FACE_SKIN | crate::M_ROLE_BODY_SKIN => {
                            crown = crown.max(vertex.pos[1])
                        }
                        crate::M_ROLE_CLOTH
                            if fit.is_some() || (vertex.uv[0] >= 32768 && (16384..32768).contains(&vertex.uv[1])) =>
                        {
                            sole = sole.min(vertex.pos[1])
                        }
                        _ => {}
                    }
                }
                ensure!(
                    sole.abs() < 0.12 && (1.2..2.5).contains(&(crown - sole)),
                    "invalid fitted target stature"
                );
                portrait.crown_y = Some(crown);
                crown - sole
            };
            let mut gpu = crate::GpuModel {
                class: crate::CLASS_PERSON,
                joints: 55,
                skeleton: palette,
                ..Default::default()
            };
            portrait.stature_m = Some(stature);
            if let Some(fit) = &mut fit {
                gpu.skeleton = fit.rest.bake(&mut builder.lib, palette, &cast.pivots, &lod.vertices, &lod.indices)?;
            }
            let skeleton = gpu.skeleton;
            for (level, dst) in gpu.meshes.iter_mut().enumerate() {
                if level > 0 {
                    // Always simplify the body on its own. The open locks
                    // follow their original guide grids at the new density.
                    lod.vertices.truncate(body_len.0);
                    lod.indices.truncate(body_len.1);
                    let (budget, tolerance) = people_lod::TARGETS[level - 1];
                    let budget = locks.as_ref().map_or(budget, |b| b.body_budget(level, budget));
                    let extra = if level == 1 {
                        &mesh.extra[..body_vertices]
                    } else {
                        &[]
                    };
                    let sources = if level == 1 && fit.is_some() {
                        Some(lod1_sources.insert(Vec::new()))
                    } else {
                        None
                    };
                    lod = smaller(
                        &lod,
                        budget,
                        tolerance,
                        extra,
                        fit.as_ref().map(|f| (f, level)),
                        sources,
                    )?;
                }
                if level > 0 {
                    body_len = (lod.vertices.len(), lod.indices.len());
                    if let Some(locks) = &locks {
                        let sources = if level == 1 { lod1_sources.as_mut() } else { None };
                        locks.reduced(&mut lod, level, sources);
                    }
                }
                ensure!(
                    (1.2..2.5).contains(&(lod.max[1] - lod.min[1])) && lod.min[1].abs() < 0.12,
                    "check LOD {level} height and sole contact"
                );
                for vertex in &mut lod.vertices {
                    let role = crate::vertex_role(vertex.tag);
                    vertex.tag = crate::tag_with_role(materials[role as usize - 1], 0, role);
                }
                let base_vertex = builder.lib.vertices.len();
                let block = MorphBlock {
                    header: builder.lib.morph_headers.len(),
                    rows: mesh.morphs.headers.len(),
                    delta: builder.lib.morph_deltas.len(),
                };
                *dst = builder.tier_with_hero(
                    &lod,
                    u32::MAX,
                    skeleton,
                    gpu.joints,
                    (level == 0).then_some(mesh.extra.as_slice()),
                    (level == 0).then_some(&mesh.morphs),
                );
                if let Some(chest) = &chest {
                    chest.apply(
                        &mut builder.lib.vertices[base_vertex..],
                        &mut builder.lib.hero_extra[base_vertex..],
                    );
                }
                if level == 0 && let Some(k) = &mut knees {
                    k.record(base_vertex, &builder.lib.hero_extra[base_vertex..], None)?;
                }
                if level == 0 && block.rows > 0 {
                    if let Some(first) = first_morphs[target] {
                        reuse_morph_prefix(&mut builder.lib, first, block, base_vertex);
                        // Verify the full remap against this assembly's local
                        // stream, including non-contiguous unanimated vertices.
                        let lib = &builder.lib;
                        for (v, &original) in lib.hero_extra[base_vertex..]
                            .iter()
                            .zip(&mesh.morphs.vertex_header)
                        {
                            if original == u32::MAX {
                                ensure!(
                                    v.morph_vertex == original,
                                    "unexpected expression assignment"
                                );
                                continue;
                            }
                            let from = mesh.morphs.headers[original as usize];
                            let to = lib.morph_headers[v.morph_vertex as usize];
                            let n = from.delta_count as usize;
                            let a = from.delta_offset as usize;
                            let b = to.delta_offset as usize;
                            ensure!(
                                to.delta_count == from.delta_count
                                    && mesh.morphs.deltas[a..a + n] == lib.morph_deltas[b..b + n],
                                "expression remap mismatch"
                            );
                        }
                    } else {
                        first_morphs[target] = Some(block);
                    }
                }
            }
            if let Some((mut tier, mut sources, shell)) = near {
                if residents && !eye_overlay {
                    ensure!(shell.is_empty(), "unexpected resident eye overlay");
                } else {
                    ensure!(!shell.is_empty(), "reduced live head lost its eye overlay");
                }
                let base_vertex = builder.lib.meshes[gpu.meshes[0] as usize].base_vertex as usize;
                if let Some(ray) = lod1_sources.as_deref() {
                    let count = sources.len();
                    let map = trace_sources(&mut sources, ray, vertex_count as usize)?;
                    for &i in &sources[count..] {
                        tier.vertices.push(builder.lib.vertices[base_vertex + i as usize]);
                    }
                    reduced_trace = Some((sources.len() as u32, map));
                }
                for (v, &i) in tier.vertices.iter_mut().zip(&sources) {
                    let full = &builder.lib.vertices[base_vertex + i as usize];
                    v.tag = full.tag;
                    // Some trace vertices are already full-detail copies.
                    // Gather the fitted cloth once without disturbing the
                    // knee correction or the simplified texture corners.
                    if chest.is_some() && crate::vertex_role(full.tag) == crate::M_ROLE_CLOTH {
                        v.pos = full.pos;
                        v.normal = full.normal;
                    }
                    if let Some(&z) = inner.get(&(i as usize)) {
                        v.pos[2] = z;
                    }
                }
                // Reuse the exact full-detail tangent, UV set and already
                // rebased sparse header. No second copy of the morph bank.
                let start = builder.lib.vertices.len();
                let id = builder.tier(&tier, u32::MAX, skeleton, gpu.joints);
                let (source, dest) = builder.lib.hero_extra.split_at_mut(start);
                for (v, &i) in dest.iter_mut().zip(&sources) {
                    *v = source[base_vertex + i as usize];
                }
                if tailor {
                    garment::settle_hem(&mut builder.lib.vertices[start..], dest, &tier.indices, |_, _| {});
                }
                if let Some(k) = &mut knees {
                    k.record(start, dest, Some(&sources))?;
                }
                installed.eye_overlays.insert(id, shell);
                portrait.mesh = Some(id);
            }
            let lib = &mut builder.lib;
            let model = lib.models.len() as u32;
            if portraits {
                ensure!(
                    !overlay.is_empty() && groom.is_some_and(|id| lib.strand_grooms[id].flags & 2 != 0),
                    "missing optical overlays or measured scalp for {name}"
                );
            }
            if let Some(source) = &detail_source {
                installed.optical_sources.insert(model, source.model);
            } else if optical_source {
                installed.optical_sources.insert(model, model);
            }
            installed.register_portrait(model, portrait);
            if !overlay.is_empty() {
                installed.eye_overlays.insert(gpu.meshes[0], overlay);
            }
            gpu.center = ((lo + hi) * 0.5).to_array();
            gpu.radius = (hi - lo).length() * 0.5 + 0.25;
            lib.models.push(gpu);
            installed.models.push(model);
            installed.names.push(name.to_owned());
            if lib.meta.people_models.is_empty() {
                lib.meta.player_model = model;
            }
            lib.meta.people_models.push(model);
            lib.meta.motion.person_group.push(group);
            lib.meta.family_heights.push(stature);
            lib.meta.builds.push(build);
            let male = hero.male;
            let sex = if male { "male-" } else { "female-" };
            let prefix = if residents { "metahuman-resident" } else { "metahuman" };
            lib.meta.model_names.push(format!("{prefix}-{sex}{name}"));
            let main = lib.meshes[gpu.meshes[0] as usize];
            let mut meta = HeroModelMeta {
                model,
                lod0_mesh: gpu.meshes[0],
                base_vertex: main.base_vertex as u32,
                vertex_count,
                hd_head_layer,
                has_morphs: !mesh.morphs.deltas.is_empty(),
                // Keep the native photometric iris path for faces whose
                // eyes have independent charts and signed iris coordinates.
                // Animation uses the fitted frame. The model name and
                // source inventory describe the authored body.
                is_male: build.map_or(male, |p| p.frame < 0.),
                age_wrinkle: 1,
                hair_rgb: hero.hair_rgb,
                skin_melanin: hero.melanin,
                iris_color_idx: hero.iris,
                eye_left: hero.eyes[0],
                eye_right: hero.eyes[1],
                head_center: hero.head_center,
                default_grooms: [u32::MAX; 4],
                ..Default::default()
            };
            if let Some(id) = groom {
                meta.face_first_index = main.first_index;
                meta.face_tri_count = lib.strand_grooms[id].attach_tri_count;
                meta.default_grooms[0] = id as u32;
            }
            if let Some(fit) = &fit {
                for anchor in [&mut meta.head_center, &mut meta.eye_left, &mut meta.eye_right] {
                    for (v,d) in anchor.iter_mut().zip(fit.rest.head_offset.to_array()) {
                        *v += d;
                    }
                }
            }
            lib.meta.hero_models.push(meta);
            if let Some(fit) = fit {
                eprintln!("MetaHuman fit {} on {name}. Source spacing, 55 joints", fit.digest);
                installed.fitted.insert(model, FittedModel {
                    knees,
                    rest: Box::new(fit.rest),
                    lod1_sources: lod1_sources.context("missing fitted vertex map")?,
                    reduced_trace,
                });
            }
            eprintln!(
                "MetaHuman actor: {} model {model}, {vertex_count} vertices, {:?} triangles, {} source deltas",
                name,
                gpu.meshes.map(|m| lib.meshes[m as usize].index_count / 3),
                source_deltas
            );
        }
        if portraits {
            let eye_count = count + installed.portraits.values().filter(|p| p.mesh.is_some()).count();
            ensure!(installed.eye_overlays.len() == eye_count && installed.models.iter().all(|id| {
                let mesh = builder.lib.models[*id as usize].meshes[0];
                !installed.eye_overlay(mesh).is_empty()
                    && installed.portrait_mesh_for(*id).is_none_or(|m| !installed.eye_overlay(m).is_empty())
            }), "missing optical overlays or measured scalp");
            eprintln!("MetaHuman actor manifest {}", installed.manifest_sha256);
        }
        installed.appearances = Some(assembly);
        if residents {
            builder.lib.meta.metahuman_crowd = Some(installed);
        } else {
            builder.lib.meta.metahuman_actor = Some(installed);
        }
        let meta = &mut builder.lib.meta;
        meta.people_source = "metahuman".into();
        let mut slots = Vec::new();
        if let Some(crowd) = &meta.metahuman_crowd {
            for slot in 0..crowd.models.len() {
                if meta.metahuman_actor.as_ref().is_some_and(|lead| crowd.shares_face(slot, lead)) {
                    continue;
                }
                // without an actor the player wears a resident: no passer-by does
                if crowd.models.len() > 1 && crowd.models[slot] == meta.player_model {
                    continue;
                }
                slots.push(crowd.first_pool + slot);
            }
        }
        meta.resident_slots = Some(slots);
        builder.lib.prepare_live_mesh_spans();
        Ok(builder.lib)
    }
}
#[cfg(test)]
mod validation_tests {
    use super::*;

    #[test]
    fn an_ear_turn_preserves_both_ends_without_pinning_the_cheek_or_atlas() {
        let mut src = CookedTier::default();
        let mut extra = Vec::new();
        for (u, chart, normal) in [
            (7800, 0x11, [0, 0, 127, 0]),
            (12000, 0x11, [90, 0, 90, 0]),
            (12000, 0x11, [40, 0, 121, 0]),
            (61000, 0x11, [127, 0, 0, 0]),
            (57500, 0x11, [0, 0, 127, 0]),
            (57500, 0x59, [127, 0, 0, 0]),
            (57000, 0x11, [0, 0, 127, 0]),
        ] {
            src.vertices.push(AgentVertex { normal, ..Default::default() });
            extra.push(HeroVertexExtra { hd_uv: [u, 26000], attrs: [127, 0, 0, chart], ..Default::default() });
        }
        for fan in [[0, 1, 2, 3, 4, 2, 5, 4, 6], [2, 1, 0, 2, 4, 3, 6, 4, 5]] {
            let mut locks = [false; 7];
            lock_ear_folds(&src, &fan, &extra, &mut locks);
            assert_eq!(locks, [true, true, false, true, true, false, false]);
        }
    }

    #[test]
    fn portrait_reduction_keeps_open_fans_and_large_blinks_only() {
        use crate::morphs::{AK_EYE_BLINK_L, AK_EYE_BLINK_R, AK_JAW_OPEN};
        let mut extra = vec![HeroVertexExtra::default(); 8];
        for v in &mut extra[..5] {
            v.attrs[3] = 0x11;
        }
        // A closed centre, a split perimeter and an unrelated cloth patch.
        let mut locks = [false; 8];
        locks[6] = true;
        let fan = [0, 1, 2, 0, 3, 2, 0, 3, 4, 4, 1, 0, 5, 6, 7];
        lock_face_seams(&fan, &extra, &mut locks);
        assert_eq!(locks, [false, true, true, true, true, false, true, false]);

        let dy = |key: usize, metres| pack_morph_delta(key as u16, Vec3::Y * metres, Vec3::ZERO);
        let m = finalize_morphs(vec![
            vec![dy(AK_EYE_BLINK_L, -0.004)],
            vec![dy(AK_EYE_BLINK_R, 0.002), dy(AK_JAW_OPEN, 0.018)],
            vec![dy(AK_EYE_BLINK_L, 0.002), dy(AK_EYE_BLINK_R, 0.002)],
            vec![],
        ]);
        let lids: Vec<_> = m.vertex_header.iter().map(|&row| moving_lid(&m, row)).collect();
        assert_eq!(lids, [true, false, true, false]);
    }

    #[test]
    fn portrait_models_do_not_share_live_meshes_or_speech_controls() {
        let cast = Installed::test_portraits([73, 81]);
        assert_eq!(cast.portrait_mesh_for(73), Some(17));
        assert_eq!(cast.portrait_mesh_for(81), Some(31));
        assert_eq!(cast.portrait_mesh_for(99), None);
        assert_eq!(cast.portrait_hair_for(73).unwrap().as_str(), "bun");
        assert_eq!(cast.portrait_hair_for(81).unwrap().as_str(), "side-part");
        assert_eq!(cast.portrait_hair_for(99), None);
        assert!(cast.speech_rig_for(73));
        assert!(!cast.speech_rig_for(81) && !cast.speech_rig_for(99));
        assert_eq!(cast.stature_for(81), Some(1.88));
        assert_eq!(cast.crown_for(81), Some(1.87));
        assert_eq!(cast.stature_for(99), None);
        assert_eq!(cast.crown_for(99), None);
        assert_eq!(cast.portrait_mesh, cast.portrait_mesh_for(73));
        assert_eq!(cast.speech_rig, cast.speech_rig_for(73));
        assert_eq!(cast.stature_m, cast.stature_for(73));
        assert_eq!(cast.crown_y, cast.crown_for(73));
    }

    #[test]
    fn profile_wardrobes_accept_all_explicit_styles_on_both_frames() {
        use crate::PortraitHair::*;
        for feminine in [true, false] {
            let build = crate::humans::Build::starting(feminine);
            for key in [0, 1, 2, 16, u64::MAX] {
                for cut in [Source, Bun, SidePart, Crop, Ponytail, Waves, Lob] {
                    assert_eq!(profile_cut(cut, key, build), cut);
                }
            }
        }
    }

    #[test]
    fn portrait_styles_follow_heads_across_look_order_and_cast_growth() {
        use crate::PortraitHair::{Bun, Crop, SidePart, Source, Varied};
        assert_eq!([0, 1, 2].map(|head| portrait_cut(Varied, head)), [Bun, SidePart, Source]);
        assert_eq!([1, 0].map(|head| portrait_cut(Varied, head)), [SidePart, Bun]);
        assert_eq!(portrait_cut(Varied, 6), Crop);
        use crate::PortraitHair::{All, Lob, Ponytail, Waves};
        let full = (0..8).map(|i| portrait_cut(All, i)).collect::<Vec<_>>();
        for cut in [Bun, SidePart, Source, Crop, Ponytail, Waves, Lob] {
            assert!(full.contains(&cut), "missing cut {cut:?}");
        }
        assert_eq!(All.resolve(0), Source);
        assert_eq!(portrait_cut(All, 0), Waves);
        for cut in [Bun, Crop, SidePart, Source] {
            for head in 0..8 {
                assert_eq!(portrait_cut(cut, head), cut);
            }
        }
    }

    #[test]
    fn primary_cut_and_fit_survive_repacking_and_role_changes() {
        use crate::PortraitHair::{All, Bun, SidePart, Source, Varied};
        let mut key = FaceKey { generator: "ca".repeat(32), seed: 42, identity: 2 };
        for slot in [0, 1, 7] {
            let head = hair_index(Some(&key), slot);
            assert_eq!(portrait_cut(Varied, head), SidePart);
            assert_eq!(portrait_cut(All, head), SidePart);
            assert_eq!(portrait_cut(Bun, head), Bun);
        }
        let dna = "ab".repeat(32);
        let lead = HeadOrigin::new(&dna, Some(&key), Some(false));
        assert_eq!(lead.fit, HeadOrigin::new(&dna, Some(&key), None).fit);
        assert_ne!(lead.fit, HeadOrigin::new(&"ef".repeat(32), Some(&key), None).fit);
        key.identity = 3;
        assert_eq!(portrait_cut(Varied, hair_index(Some(&key), 0)), Source);
        assert_ne!(lead.fit, HeadOrigin::new(&dna, Some(&key), None).fit);
    }

    #[test]
    fn resident_identity_compares_seed_and_person_across_exports() {
        use serde_json::json;
        let read = |seed: u64, id: u64, digest: &str| FaceKey::read(&json!({
            "inputs":{"identity":{"generator_sha256":"ac".repeat(32), "seed":seed,
                "identity":id,"outputs":[{"sha256":digest.repeat(32)}]}}
        }));
        let actor = Installed { models: vec![9], faces: vec![read(42, 2, "ef")], ..Default::default() };
        let residents = Installed {
            models: vec![1, 2, 3, 4],
            faces: vec![read(42, 1, "bc"), read(42, 2, "ff"), read(43, 2, "bc"), None],
            ..Default::default()
        };
        assert_eq!([0, 1, 2, 3].map(|s| residents.shares_face(s, &actor)), [false, true, false, false]);
    }

    #[test]
    fn portrait_identity_distinguishes_fitted_heads_from_shared_source_dna() {
        use serde_json::json;
        let mut proof = json!({"inputs":{"face":{"sha256":"ab".repeat(32)}}});
        let mut used = BTreeSet::new();
        verify_portrait_identity(&proof, &mut used).unwrap();
        assert!(verify_portrait_identity(&proof, &mut used).is_err());
        proof["inputs"]["identity"] = json!({"outputs":[{"sha256":"cd".repeat(32)}]});
        verify_portrait_identity(&proof, &mut used).unwrap();
        assert!(verify_portrait_identity(&proof, &mut used).is_err());
        proof["inputs"]["identity"]["outputs"][0]["sha256"] = json!("broken");
        assert!(verify_portrait_identity(&proof, &mut used).is_err());
    }

    #[test]
    fn portrait_pack_requires_exactly_one_verified_look_per_distinct_head() {
        use serde_json::json;
        let actor = |name: &str| {
            let mut digests = BTreeMap::new();
            let maps = ["head.bc3", "head.bc5", "skin.bc3", "body.bc3", "body.bc5", "crowd.rgba"];
            for file in collection::PARTS.into_iter().chain(maps).chain([scalp::FILE, "provenance.json"]) {
                digests.insert(file, hex_digest(format!("{name}/{file}").as_bytes()));
            }
            json!({
                "name": name, "source": "fixture", "license": "test", "sha256": digests,
                "hero": {"male": false, "head_center": [0,1.6,0,0.23],
                    "eyes": [[-0.03,1.62,0.08,0.012],[0.03,1.62,0.08,0.012]],
                    "hair_rgb": [0.1,0.1,0.1], "iris": 1, "melanin": 5,
                    "res": 4096, "body_res": 2048}
            })
        };
        let target = |id: usize| json!({
            "head": format!("head-{id}"), "body": format!("body-{id}"),
            "grooms": ["hair-0", "hair-1"], "garments": ["outfit-0", "outfit-1"],
            "footwear": "shoes-0"
        });
        let raw = json!({
            "version": 1, "pivots": [], "actors": [actor("A"), actor("B")],
            "collection": {"version": 1, "targets": [target(1), target(2)], "looks_per_target": 1}
        });
        let validate = |value, mode, has_profile| -> Result<()> {
            let cast: Cast = serde_json::from_value(value)?;
            validate_layers(&cast.actors)?;
            let registry = cast.collection.build(&cast.actors)?;
            cast.validate_portraits(&registry, mode, has_profile)
        };
        validate(raw.clone(), LocalCast::Styled, false).unwrap();
        // Every actor requires a registered collection and mapped surfaces.
        let mut bad = raw.clone();
        bad.as_object_mut().unwrap().remove("collection");
        assert!(validate(bad, LocalCast::Styled, false).is_err());
        for field in ["hero","license","source"] {
            let mut bad = raw.clone();
            bad["actors"][0][field] = if field == "hero" { json!(null) } else { json!(" ") };
            assert!(validate(bad, LocalCast::Styled, false).is_err());
        }
        for name in ["head.bc5","body.bc3","crowd.rgba","skin.bc3","head.eom"] {
            let mut bad = raw.clone();
            bad["actors"][0]["sha256"].as_object_mut().unwrap().remove(name);
            assert!(validate(bad, LocalCast::Styled, false).is_err());
        }
        let mut wrong = raw.clone();
        for name in ["mesh.eom", "mesh1.eom", "mesh2.eom", "mesh3.eom"] {
            wrong["actors"][0]["sha256"][name] = json!("ab".repeat(32));
            assert!(validate(wrong.clone(), LocalCast::Styled, false).is_err());
        }
        let mut orphan = raw.clone();
        orphan["actors"][0]["sha256"]["hair.bc3"] = json!("aa".repeat(32));
        assert!(validate(orphan,LocalCast::Styled,false).is_err());
        for male in [true,false] {
            let mut edited=raw.clone();
            edited["actors"][0]["male"]=json!(male);
            edited["actors"][0]["hero"]["male"]=json!(male);
            validate(edited.clone(),LocalCast::Styled,false).unwrap();
            edited["actors"][0]["hero"]["male"]=json!(!male);
            assert!(validate(edited,LocalCast::Styled,false).is_err());
        }
        assert!(validate(raw.clone(), LocalCast::Single, false).is_err());
        assert!(validate(raw.clone(), LocalCast::Styled, true).is_err());
        let mut bad = raw.clone();
        bad["collection"]["looks_per_target"] = json!(2);
        assert!(validate(bad, LocalCast::Styled, false).is_err());
        let mut bad = raw.clone();
        bad["actors"][1]["sha256"]["head.eom"] = raw["actors"][0]["sha256"]["head.eom"].clone();
        assert!(validate(bad, LocalCast::Styled, false).is_err());
        let mut bad = raw.clone();
        bad["actors"][1]["sha256"].as_object_mut().unwrap().remove(scalp::FILE);
        assert!(validate(bad, LocalCast::Styled, false).is_err());
        let mut bad = raw.clone();
        bad["actors"][1]["hero"]["res"] = json!(2048);
        assert!(validate(bad, LocalCast::Styled, false).is_err());
        let mut single = raw;
        single["actors"].as_array_mut().unwrap().pop();
        single["collection"]["targets"].as_array_mut().unwrap().pop();
        validate(single, LocalCast::Single, true).unwrap();
    }

    #[test]
    fn metahuman_dye_is_exclusive_to_seeded_resident_cloth() {
        for mode in [LocalCast::Single, LocalCast::Styled, LocalCast::Profiles(42),
            LocalCast::Residents(None), LocalCast::Residents(Some(0))]
        {
            for role in 1..=crate::M_ROLE_CLOTH {
                let flags = mode.material_flags(role);
                let expected = matches!(mode, LocalCast::Residents(Some(0)) | LocalCast::Profiles(_)) && role == crate::M_ROLE_CLOTH;
                assert_eq!(flags & crate::M_RESIDENT_DYE != 0, expected);
                assert_eq!(flags & !crate::M_RESIDENT_DYE,
                    M_ATLAS | M_HERO_HEAD | (role << crate::M_PERSON_ROLE_SHIFT));
            }
        }
    }

    #[test]
    fn metahuman_sharing_preserves_all_packed_expression_rows() {
        let mut lib = Library::default();
        let mut first = None;
        let mut expected = Vec::new();
        // Include a complete repeat, two different tail ranges, and a
        // first-row mismatch. Check every earlier lookup after each install.
        for words in [
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [1, 2, 3, 5],
            [1, 2, 7, 8],
            [9, 2, 3, 4],
        ] {
            let base = lib.hero_extra.len();
            let block = MorphBlock {
                header: lib.morph_headers.len(),
                rows: 3,
                delta: lib.morph_deltas.len(),
            };
            for (first_word, count) in [(0, 2), (2, 1), (3, 1)] {
                let row: Vec<_> = words[first_word..first_word + count]
                    .iter()
                    .map(|&w| crate::HeroMorphDelta {
                        dnz_pad: w,
                        ..Default::default()
                    })
                    .collect();
                lib.hero_extra.push(HeroVertexExtra {
                    morph_vertex: lib.morph_headers.len() as u32,
                    ..Default::default()
                });
                lib.morph_headers.push(crate::HeroMorphHeader {
                    delta_offset: lib.morph_deltas.len() as u32,
                    delta_count: count as u32,
                });
                lib.morph_deltas.extend_from_slice(&row);
                expected.push(row);
            }
            lib.hero_extra.push(HeroVertexExtra {
                morph_vertex: u32::MAX,
                ..Default::default()
            });
            expected.push(Vec::new());
            if let Some(prev) = first {
                reuse_morph_prefix(&mut lib, prev, block, base);
            } else {
                first = Some(block);
            }
            for (extra, original) in lib.hero_extra.iter().zip(&expected) {
                if original.is_empty() {
                    assert_eq!(extra.morph_vertex, u32::MAX);
                    continue;
                }
                let header = lib.morph_headers[extra.morph_vertex as usize];
                let begin = header.delta_offset as usize;
                assert_eq!(
                    &lib.morph_deltas[begin..begin + header.delta_count as usize],
                    original
                );
            }
        }
        assert_eq!(lib.morph_headers.len(), 3 + 1 + 2 + 3);
        assert_eq!(lib.morph_deltas.len(), 4 + 1 + 2 + 4);
    }

    #[test]
    fn metahuman_collection_binds_sources_and_parts_to_the_actor() {
        use serde_json::json;

        let source = json!({
            "origin":"fixture", "revision":"r1", "license":"fixture license",
            "license_path":"../licenses/test.txt", "license_sha256":"12".repeat(32),
            "sha256":"34".repeat(32)
        });
        let mut actor: Actor = serde_json::from_value(json!({
            "name":"A", "source":"fixture", "license":"fixture license", "sha256":{},
            "hero":{"male":false,"head_center":[0,1.6,0,0.23],
                "eyes":[[-0.03,1.62,0.08,0.012],[0.03,1.62,0.08,0.012]],
                "hair_rgb":[0.1,0.1,0.1],"iris":1,"melanin":5,"res":1024}
        }))
        .unwrap();
        let mut proof = json!({
            "name":"A", "inputs":{"face":source, "body":source}, "parts":{}
        });
        for name in collection::PARTS {
            let digest = hex_digest(name.as_bytes());
            proof["parts"][name] = json!({"sha256": digest});
            actor.sha256.insert(name.into(), digest);
        }
        verify_collection_record(&actor, &proof).unwrap();
        for kind in ["face", "body"] {
            let mut broken = proof.clone();
            let record = broken["inputs"][kind].as_object_mut().unwrap();
            record.remove("license_path");
            record.remove("license_sha256");
            assert!(verify_collection_record(&actor, &broken).is_err());
            for field in ["revision", "origin", "sha256"] {
                let mut broken = proof.clone();
                broken["inputs"][kind][field] = json!(" ");
                assert!(verify_collection_record(&actor, &broken).is_err());
            }
        }
        assert!(verify_collection_record(&actor, &json!({"name":"A"})).is_err());
        let mut renamed = proof.clone();
        renamed["name"] = json!("B");
        assert!(verify_collection_record(&actor, &renamed).is_err());
        actor.sha256.insert("head.eom".into(), "ab".repeat(32));
        assert!(verify_collection_record(&actor, &proof).is_err());
    }

    fn triangle() -> Vec<u8> {
        let mut bytes = b"EOH1".to_vec();
        for n in [3u32, 3, 3] {
            bytes.extend(n.to_le_bytes());
        }
        for [x, y] in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
            for f in [x, y, 0.0, 0.0, 0.0, 1.0, x, y, x, y] {
                bytes.extend(f.to_le_bytes());
            }
            bytes.extend([0, 0, 0, 0, 255, 0, 0, 0, 192, 114, 250, 17]);
        }
        for i in 0u32..3 {
            bytes.extend(i.to_le_bytes());
        }
        // A shape on two vertices and two shapes on one vertex are both valid.
        for [index, shape] in [[0u32, 23], [1, 23], [0, 24]] {
            bytes.extend(index.to_le_bytes());
            bytes.extend(shape.to_le_bytes());
            bytes.extend([0u8; 24]);
        }
        bytes
    }

    #[test]
    fn assembled_skin_rejects_unit_normals_from_the_wrong_corners() {
        let mut bytes = triangle();
        decode_mesh(&bytes, true).unwrap();
        // Reverse the majority of the normals without changing lengths,
        // vertex positions, winding, or the normal stream's byte count.
        for i in 0..2 {
            let z = 16 + 52 * i + 20;
            bytes[z..z + 4].copy_from_slice(&(-1.0f32).to_le_bytes());
        }
        let error = decode_mesh(&bytes, true).err().expect("permuted skin");
        assert!(error.to_string().contains("inconsistent facial normals"));
        for i in 0..3 {
            bytes[16 + 52 * i + 51] = 0x86; // double-sided hair
        }
        decode_mesh(&bytes, true).unwrap();
    }

    #[test]
    fn metahuman_groom_reduces_only_with_an_opaque_underlay() {
        let mut mesh = decode(&triangle()).unwrap();
        let src = &mut mesh.tier;
        for v in &mut src.vertices {
            v.tag = crate::tag_with_role(0, 0, crate::M_ROLE_HAIR);
        }
        for i in 0..3 {
            let mut v = src.vertices[i];
            v.pos[2] += 0.01;
            src.vertices.push(v);
        }
        src.indices.extend([3, 4, 5]);
        let mut extra = vec![HeroVertexExtra::default(); 6];
        for v in &mut extra[..3] {
            v.attrs = [150, 0, 255, 6];
        }
        for v in &mut extra[3..] {
            v.attrs = [crate::HERO_GROOM_FLYAWAY, 127, 128, 0x86];
        }
        let baseline = smaller(src, 20, 0.0, &[], None, None).unwrap();
        let legacy = smaller(src, 20, 0.0, &extra, None, None).unwrap();
        assert_eq!(baseline.indices, legacy.indices);
        assert_eq!(legacy.indices.len(), 6);
        for v in &mut extra[..3] {
            v.attrs[0] = 0xfd;
        }
        // Three tagged vertices outside the index buffer carry no hair.
        let both = std::mem::replace(&mut src.indices, vec![3, 4, 5]);
        let fibres = smaller(src, 20, 0.0, &extra, None, None).unwrap();
        assert_eq!(fibres.indices.len(), 3);
        assert!(fibres.vertices.iter().all(|v| v.pos[2] == 0.01));
        src.indices = both;

        let marked = extra[2].attrs;
        for (marker, role) in [(150, crate::M_ROLE_HAIR), (0xfd, crate::M_ROLE_CLOTH)] {
            extra[2].attrs[0] = marker;
            extra[2].attrs[3] = role as u8;
            src.vertices[2].tag = crate::tag_with_role(0, 0, role);
            let mixed = smaller(src, 20, 0.0, &extra, None, None).unwrap();
            assert_eq!(mixed.indices.len(), 6);
            assert!(mixed.vertices.iter().any(|v| v.pos[2] == 0.01));
        }
        extra[2].attrs = marked;
        src.vertices[2].tag = crate::tag_with_role(0, 0, crate::M_ROLE_HAIR);

        let reduced = smaller(src, 20, 0.0, &extra, None, None).unwrap();
        assert_eq!(reduced.indices.len(), 3);
        assert_eq!(reduced.vertices.len(), 3);
        assert!(reduced.vertices.iter().all(|v| v.pos[2] == 0.0));
    }

    #[test]
    fn metahuman_groom_requires_valid_density_geometry_before_reduction() {
        let mut data = triangle();
        for i in 0..3 {
            let attrs = 16 + 52 * i + 48;
            data[attrs] = 0xfd;
            data[attrs + 3] = crate::M_ROLE_HAIR as u8;
        }
        assert!(decode(&data).is_ok());
        // The three vertices retain distinct UVs even when collinear.
        let y = 16 + 2 * 52 + 4;
        data[y - 4..y].copy_from_slice(&0.5f32.to_le_bytes());
        for invalid in [0.0f32, f32::NAN, f32::INFINITY] {
            data[y..y + 4].copy_from_slice(&invalid.to_le_bytes());
            assert!(decode(&data).is_err());
        }
    }

    #[test]
    fn metahuman_fit_keeps_neck_seams_near_the_collar_across_cell_boundaries() {
        use crate::{M_ROLE_CLOTH, M_ROLE_FACE_SKIN, M_ROLE_HAIR};
        let point = |x, role| AgentVertex {
            pos: [x, 1.5, 0.0],
            tag: crate::tag_with_role(0, 0, role),
            ..Default::default()
        };
        let mut split = point(-0.003, M_ROLE_FACE_SKIN);
        split.uv = [1, 1];
        let src = CookedTier {
            vertices: vec![
                point(-0.003, M_ROLE_FACE_SKIN),
                split,
                point(0.003, M_ROLE_CLOTH),
                point(0.003, M_ROLE_HAIR),
                point(0.08, M_ROLE_CLOTH),
                point(-0.08, M_ROLE_FACE_SKIN),
            ],
            min: [-0.08, 0.0, 0.0],
            max: [0.08, 1.8, 0.0],
            ..Default::default()
        };
        assert_eq!(
            lock_collar(&src, 1.35, 1.57, 0.004),
            [true, true, false, false, false, false]
        );
    }

    #[test]
    fn portrait_trace_maps_every_ray_vertex_and_retains_shared_seams() {
        let mut sources = vec![11, 3, 4, 3];
        let ray = [11, 2, 3, 8, 8, 2];
        let map = trace_sources(&mut sources, &ray, 12).unwrap();
        assert_eq!(sources, [11, 3, 4, 3, 2, 8]);
        let picked: Vec<_> = map.iter().map(|&i| sources[i as usize]).collect();
        assert_eq!(picked, ray);
        assert!(trace_sources(&mut sources, &[12], 12).is_err());
        assert!(trace_sources(&mut vec![12], &[], 12).is_err());
    }

    #[test]
    fn metahuman_lod1_sources_follow_uv_repair_duplicates() {
        let mut src = decode(&triangle()).unwrap().tier;
        // Model the atlas collapse that the simplifier is allowed to leave.
        // All three UVs coincide, requiring both repair branches to split
        // a vertex while keeping its skin binding.
        src.indices = vec![2, 0, 1];
        for (i, v) in src.vertices.iter_mut().enumerate() {
            v.uv = [32768, 32768];
            v.joints = [i as u8, 25, 0, 0];
            v.weights = [215 - i as u8, 40 + i as u8, 0, 0];
        }
        let mut sources = Vec::new();
        let lod = smaller(&src, 1, 0.0, &[], None, Some(&mut sources)).unwrap();
        let without_sources = smaller(&src, 1, 0.0, &[], None, None).unwrap();
        assert_eq!(lod.vertices, without_sources.vertices);
        assert_eq!(lod.indices, without_sources.indices);
        assert_eq!(sources.len(), lod.vertices.len());
        assert_eq!(sources.len(), src.vertices.len() + 2);
        for (&source, vertex) in sources.iter().zip(&lod.vertices) {
            let mut original = src.vertices[source as usize];
            for axis in 0..2 {
                assert!(vertex.uv[axis].abs_diff(original.uv[axis]) <= 1);
            }
            original.uv = vertex.uv;
            assert_eq!(*vertex, original);
        }
        let uv = [0, 1, 2].map(|i| lod.vertices[lod.indices[i] as usize].uv);
        assert!(valid_chart(uv));
    }

    pub(super) fn corrective_head(keys: &[u32]) -> Vec<u8> {
        let mut bytes = triangle();
        bytes[..4].copy_from_slice(b"EOH2");
        bytes[12..16].copy_from_slice(&(keys.len() as u32).to_le_bytes());
        bytes.truncate(bytes.len() - 3 * 32);
        for key in keys {
            bytes.extend(0u32.to_le_bytes());
            bytes.extend(key.to_le_bytes());
            bytes.extend(0.003f32.to_le_bytes());
            bytes.extend([0u8; 20]);
        }
        bytes
    }

    #[test]
    fn metahuman_eoh2_preserves_controls_and_sparse_correctives() {
        let controls = [39, 48, 49, 58, 59, 62, 63];
        for (i, &a) in controls.iter().enumerate() {
            for &b in &controls[i..] {
                let keys = [0, 66, 0x8000 | (a << 8) | b];
                let head = corrective_head(&keys);
                assert!(decode(&head).is_err(), "standalone file accepted EOH2");
                let mesh = decode_mesh(&head, true).unwrap();
                assert_eq!(mesh.morphs.deltas.len(), keys.len());
                for (&d, key) in mesh.morphs.deltas.iter().zip(keys) {
                    let (shape, dp, _) = crate::morphs::unpack_morph_delta(d);
                    assert_eq!(u32::from(shape), key);
                    assert!((dp.x - 0.003).abs() < 0.000002);
                }
            }
        }
    }

    #[test]
    fn metahuman_occlusion_requires_both_globe_roles_and_ordered_shell() {
        let mut mesh = decode(&triangle()).unwrap();
        for vertex in &mut mesh.extra {
            vertex.attrs = [153, 0, 0, 0x75];
        }
        check_eye_overlay(&mesh, false, true).unwrap();
        mesh.extra[0].attrs = [156, 0, 0, 0x54];
        mesh.extra[1].attrs = [156, 0, 0, 0x55];
        assert!(check_eye_overlay(&mesh, false, true).is_err());
        let mut shell = mesh.extra[2];
        shell.attrs[0] = 155;
        mesh.extra.resize(555, shell);
        mesh.tier.indices = [3, 4, 5].repeat(980);
        check_eye_overlay(&mesh, true, true).unwrap();
        assert!(check_eye_overlay(&mesh, true, false).is_err());
        assert!(check_eye_overlay(&mesh, false, true).is_err());
        mesh.extra[1].attrs[0] = 152;
        assert!(check_eye_overlay(&mesh, true, true).is_err());
        mesh.extra[1].attrs[0] = 156;
        mesh.tier.indices[0] = 2;
        assert!(check_eye_overlay(&mesh, true, true).is_err());
    }

    #[test]
    fn metahuman_overlay_never_covers_the_crowd_atlas_or_reorders_groom_roots() {
        let mut mesh = decode(&triangle()).unwrap();
        for k in [155, 153] {
            let mut v = mesh.extra[0];
            v.attrs = [k, 0, 0, 0x75];
            mesh.extra.extend([v; 3]);
        }
        mesh.tier.indices = vec![0, 1, 2, 3, 4, 5, 2, 1, 0, 6, 7, 8];
        assert!(take_eye_overlay(&mut mesh.tier, &mesh.extra, 2).is_err());
        let shell = take_eye_overlay(&mut mesh.tier, &mesh.extra, 1).unwrap();
        assert_eq!(mesh.tier.indices, [0, 1, 2, 2, 1, 0]);
        assert_eq!(shell, [3, 4, 5, 6, 7, 8]);
        for mixed in [[0, 1, 3], [3, 6, 7], [6, 7, 2]] {
            mesh.tier.indices = mixed.to_vec();
            assert!(take_eye_overlay(&mut mesh.tier, &mesh.extra, 0).is_err());
        }
    }

    #[test]
    fn metahuman_eoh2_blink_keys_only_follow_the_same_eye() {
        for (role, marker) in [(0x11, 0), (0x87, 0), (0x75, 153), (0x75, 155)] {
            for (a, b, allowed) in [
                (23, 23, true),
                (24, 24, true),
                (23, 24, false),
                (24, 23, false),
                (24, 39, false),
                (22, 22, false),
            ] {
                let mut head = corrective_head(&[0x8000 | (a << 8) | b]);
                head[16 + 51] = role;
                head[16 + 48] = marker;
                assert_eq!(decode_mesh(&head, true).is_ok(), allowed);
            }
        }
        for role in [1, 7, 0x17, 0x54, 0x58, 0x75] {
            let mut head = corrective_head(&[0x8000 | (23 << 8) | 23]);
            head[16 + 51] = role;
            assert!(decode_mesh(&head, true).is_err());
        }
    }

    #[test]
    fn metahuman_eoh2_rejects_invalid_roles_keys_and_limits() {
        let valid = 0x8000 | (39 << 8) | 58;
        let head = corrective_head(&[valid]);
        let mut old = head.clone();
        old[..4].copy_from_slice(b"EOH1");
        assert!(decode_mesh(&old, true).is_err());
        for keys in [&[][..], &[0, 66], &[valid, valid]] {
            assert!(decode_mesh(&corrective_head(keys), true).is_err());
        }
        for key in [
            67,
            0x7fff,
            0x8000,
            0x8000 | (58 << 8) | 39,
            0x8000 | (23 << 8) | 58,
            0x8000 | (39 << 8) | 61,
            0x8000 | (39 << 8) | 59 | (1 << 16),
        ] {
            assert!(decode_mesh(&corrective_head(&[valid, key]), true).is_err());
        }
        for role in [1, 0x51, 0x54, 0x58, 0x87] {
            let mut bad = head.clone();
            bad[16 + 51] = role;
            assert!(decode_mesh(&bad, true).is_err());
        }
        let mut keys = vec![valid];
        keys.extend(0..15);
        assert!(decode_mesh(&corrective_head(&keys), true).is_ok());
        keys.push(15);
        assert!(decode_mesh(&corrective_head(&keys), true).is_err());
        // A distinct set of controls on each vertex fits the row cap but
        // the 25th record must exceed this three-vertex file's budget.
        let mut rows = corrective_head(&(0..25).collect::<Vec<_>>());
        let start = rows.len() - 25 * 32;
        rows[start + 4..start + 8].copy_from_slice(&valid.to_le_bytes());
        for (i, row) in rows[start..].chunks_exact_mut(32).enumerate() {
            row[..4].copy_from_slice(&((i % 3) as u32).to_le_bytes());
        }
        assert!(decode_mesh(&rows, true).is_err());
        rows.truncate(rows.len() - 32);
        rows[12..16].copy_from_slice(&24u32.to_le_bytes());
        assert!(decode_mesh(&rows, true).is_ok());
        for offset in [8, 20] {
            let mut bad = head.clone();
            let pos = bad.len() - 32 + offset;
            bad[pos..pos + 4].copy_from_slice(&3.0f32.to_le_bytes());
            assert!(decode_mesh(&bad, true).is_err());
        }
    }

    #[test]
    fn reject_collapsed_geometry_and_packed_uvs() {
        let bytes = triangle();
        assert!(decode(&bytes).is_ok());
        let vertex = 16 + 2 * 52;
        let mut flat = bytes.clone();
        flat[vertex + 4..vertex + 8].fill(0);
        assert!(decode(&flat).is_err());
        for offset in [24, 32] {
            let mut subpixel = bytes.clone();
            let y = vertex + offset + 4;
            subpixel[y..y + 4].copy_from_slice(&0.000001f32.to_le_bytes());
            assert!(decode(&subpixel).is_err(), "UV collapsed after packing");
        }
    }

    #[test]
    fn reject_repeated_expression_on_one_vertex() {
        let mut bytes = triangle();
        let last = bytes.len() - 32;
        bytes[last + 4..last + 8].copy_from_slice(&23u32.to_le_bytes());
        assert!(decode(&bytes).is_err());
    }

    #[test]
    fn rejects_unbound_or_modified_collection_records() {
        use serde_json::json;
        use std::fs;
        let root = std::env::temp_dir().join(format!(
            "eo-metahuman-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let dir = root.join("1");
        fs::create_dir_all(&dir).unwrap();
        let license = b"fixture";
        let hash = hex_digest(license);
        let mut proof = json!({"inputs":{"face":{"license_path":format!("../licenses/{hash}.txt"),"license_sha256":hash}}});
        assert!(verify_licenses(&root, &proof).is_err());
        fs::create_dir(root.join("licenses")).unwrap();
        let notice = root.join("licenses").join(format!("{hash}.txt"));
        fs::write(&notice, license).unwrap();
        verify_licenses(&root, &proof).unwrap();
        let mut nested = proof.clone();
        nested["inputs"]["identity"] = json!({"sources": [proof["inputs"]["face"]]});
        verify_licenses(&root, &nested).unwrap();
        nested["inputs"]["identity"]["sources"][0]["license_path"] = json!("../../other");
        assert!(verify_licenses(&root, &nested).is_err());
        let missing = "00".repeat(32);
        nested["inputs"]["identity"]["sources"][0] = json!({
            "license_path": format!("../licenses/{missing}.txt"), "license_sha256": missing
        });
        assert!(verify_licenses(&root, &nested).is_err());
        fs::write(&notice, b"changed").unwrap();
        assert!(verify_licenses(&root, &proof).is_err());
        proof["inputs"]["face"]["license_path"] = json!("../../notice");
        assert!(verify_licenses(&root, &proof).is_err());
        // Integrity checks on individual records need no redistributable
        // actor data. Verify both the digest and the file path here.
        let bytes = br#"{"inputs":{}}"#;
        let actor: Actor = serde_json::from_value(json!({
            "name":"record", "source":"local", "license":"test",
            "sha256":{"provenance.json":hex_digest(bytes)},
            "hero": {"male": false, "head_center":[0,1.6,0,0.23],
                "eyes":[[-0.03,1.62,0.08,0.012],[0.03,1.62,0.08,0.012]],
                "hair_rgb": [0.1,0.1,0.1], "iris":1,"melanin":5,"res":1024}
        })).unwrap();
        assert!(actor.validate().is_err());
        fs::write(dir.join("provenance.json"),bytes).unwrap();
        assert_eq!(actor.read(&dir,"provenance.json",1024).unwrap(),bytes);
        fs::write(dir.join("provenance.json"),b"changed").unwrap();
        let err = actor.read(&dir,"provenance.json",1024).unwrap_err().to_string();
        assert!(err.contains("provenance.json") && err.contains("SHA-256"));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn installs_verified_tiers_and_rejects_unbound_or_modified_assets() {
        use std::path::PathBuf;
        let Some(root) = std::env::var_os("EO_METAHUMAN_ACTOR").map(PathBuf::from) else {
            eprintln!("EO_METAHUMAN_ACTOR is unset, skipping the private collection");
            return;
        };
        let mut cast: Cast = serde_json::from_slice(&std::fs::read(root.join("cast.json")).unwrap()).unwrap();
        let mut lib = Library::default();
        lib.generator = Some(crate::wardrobe::Generator::new(42));
        let before = lib.meta.player_model;
        let palette = 7;
        lib.bones.resize(palette * 3, [0.;4]);
        crate::humans::bake(&mut lib,false);
        lib.meta.reference_palette = palette as u32;
        let pivots = lib.meta.motion.group_bind[0].clone();
        check_bind(&cast.pivots,&pivots).unwrap();
        cast.pivots[6][2] += 0.01;
        assert!(check_bind(&cast.pivots,&pivots).is_err());
        let actor = &mut cast.actors[0];
        let part = root.join("1");
        let (atlas,hd) = actor.textures(&part).unwrap();
        assert_eq!(atlas.res,256);
        assert_eq!((hd.res,hd.body_res),(4096,2048));
        drop((atlas,hd));
        for name in collection::PARTS.into_iter().chain(["provenance.json","crowd.rgba"]) {
            let original = actor.sha256.insert(name.to_owned(),"00".repeat(32)).unwrap();
            let err = actor.read(&part,name,128 << 20).unwrap_err().to_string();
            assert!(err.contains("SHA-256") && err.contains(name));
            actor.sha256.insert(name.to_owned(),original);
        }
        let installed = lib.with_metahuman_actor(&root).unwrap();
        let binding = installed.meta.metahuman_actor.as_ref().unwrap();
        assert_eq!(binding.first_pool,0);
        assert_eq!(installed.meta.people_models,binding.models);
        assert_eq!(installed.meta.player_model,before);
        assert_eq!(installed.meta.people_source,"metahuman");
        assert_eq!(binding.models.len(),1);
        let model = binding.models[0];
        let gpu = &installed.models[model as usize];
        assert_eq!(gpu.skeleton,palette as u32);
        assert_eq!(gpu.meshes.into_iter().collect::<BTreeSet<_>>().len(),4);
        for mesh in gpu.meshes {
            assert!(installed.meshes[mesh as usize].index_count > 0);
        }
        let mesh = &installed.meshes[gpu.meshes[0] as usize];
        let start = mesh.base_vertex as usize;
        let meta = &installed.meta.hero_models[0];
        let face = installed.vertices[start..start + meta.vertex_count as usize].iter()
            .find(|v| crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN).unwrap();
        let flags = installed.materials[(face.tag & 0xffff) as usize].flags;
        assert_eq!((flags & crate::M_PERSON_ROLE_MASK) >> crate::M_PERSON_ROLE_SHIFT,crate::M_ROLE_FACE_SKIN);
        assert!(meta.has_morphs && installed.morph_deltas.len() > 3);
        assert_eq!(installed.hd_heads.len(),1);
        assert_eq!(installed.meta.person_female(0),Some(!actor.hero.male));
        assert_eq!(meta.is_male,actor.hero.male);
        // Without a measured bind the source head uses the same stature
        // policy as the ordinary unprofiled residents, even on an HD layer.
        assert!(binding.actor_bind(model).is_none());
        let height = f64::from(binding.stature_for(model).unwrap());
        let factor = eo_data::stature::adult_factor(height, !actor.hero.male);
        assert_eq!(installed.meta.model_scale(model), factor * eo_data::groundscale::people());
        let detailed = Library::motion_only(42)
            .with_local_portrait(&root, None, true).unwrap();
        let lead = detailed.meta.metahuman_actor.as_ref().unwrap().models[0];
        assert_eq!(installed.meta.model_scale(model), detailed.meta.model_scale(lead));
    }
}
