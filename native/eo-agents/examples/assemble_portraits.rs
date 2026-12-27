// SPDX-License-Identifier: Apache-2.0
//! Combine independently verified private portrait cooks in recipe order.
//! Usage: assemble_portraits RECIPE.json NEW_DIRECTORY
//!
//! The recipe is a JSON array of two to eight entries, for example
//! [{"root":"one","hair":"lob","outfit":0},{"root":"two","hair":"source","outfit":1}].
//! Use each singleton's original actor/ and fit/ directories. Roots are
//! relative to the recipe. The output path is relative to the working
//! directory or absolute, with an existing parent and a fresh folder name.
//! Inputs require measured 4K head and 2K body maps, scalp and sampled actions.
//! Paths must be ordinary files and directories, without links or traversal.
use anyhow::{Context, Result, ensure};
use eo_agents::{PortraitHair, library::metahuman::expressions::Samples};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs::{self, File, Metadata},
    io::{Read, Seek, Write},
    path::{Component, Path, PathBuf},
};

const PARTS: [&str; 7] = [
    "head.eom",
    "body.eom",
    "hair.eom",
    "hair_alt.eom",
    "outfit.eom",
    "outfit_alt.eom",
    "shoes.eom",
];
const REQUIRED: [&str; 9] = [
    "provenance.json",
    "head.bc3",
    "head.bc5",
    "skin.bc3",
    "body.bc3",
    "body.bc5",
    "crowd.rgba",
    "scalp.eohair",
    "expressions.eoa",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    root: PathBuf,
    hair: String,
    outfit: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cast {
    version: u32,
    pivots: Vec<[f64; 3]>,
    actors: Vec<Actor>,
    collection: Collection,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Collection {
    version: u32,
    looks_per_target: u8,
    targets: Vec<Target>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Target {
    head: String,
    body: String,
    grooms: [String; 2],
    garments: [String; 2],
    footwear: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Actor {
    name: String,
    source: String,
    license: String,
    sha256: BTreeMap<String, String>,
    male: bool,
    hero: Hero,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Hero {
    male: bool,
    head_center: [f64; 4],
    eyes: [[f64; 4]; 2],
    iris: u8,
    hair_rgb: [f64; 3],
    melanin: u8,
    res: u32,
    body_res: u32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    version: u32,
    cast_sha256: String,
    license_sha256: String,
    surfaces_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    knees_sha256: Option<String>,
    source: Sources,
    counts: [usize; 3],
    attribution: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Sources {
    head_dna: String,
    body_dna: String,
    head_identity: String,
    body_identity: String,
    garment: String,
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn valid_sha(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn json_bytes(value: &impl Serialize) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn ordinary(meta: &Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return false;
        }
    }
    !meta.file_type().is_symlink()
}

fn directory(path: &Path) -> Result<()> {
    for dir in path.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        let meta = dir
            .symlink_metadata()
            .with_context(|| dir.display().to_string())?;
        ensure!(
            meta.is_dir() && ordinary(&meta),
            "expected ordinary directory {}",
            dir.display()
        );
    }
    Ok(())
}

fn source_file(path: &Path, cap: u64) -> Result<File> {
    let meta = path
        .symlink_metadata()
        .with_context(|| path.display().to_string())?;
    ensure!(
        meta.is_file() && ordinary(&meta) && (1..=cap).contains(&meta.len()),
        "invalid file or size {}",
        path.display()
    );
    Ok(File::open(path)?)
}

fn read_small(path: &Path, cap: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    source_file(path, cap)?
        .take(cap + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= cap,
        "file grew past limit {}",
        path.display()
    );
    Ok(bytes)
}

/// Keep the verified file open until it is copied. Recheck its content
/// during the copy so a concurrent edit cannot silently alter the output.
struct Blob {
    file: File,
    digest: String,
    length: u64,
}

impl Blob {
    fn open(path: &Path, digest: &str, cap: u64) -> Result<Self> {
        ensure!(valid_sha(digest), "invalid digest for {}", path.display());
        let file = source_file(path, cap)?;
        let length = file.metadata()?.len();
        let mut blob = Self {
            file,
            digest: digest.to_owned(),
            length,
        };
        blob.stream(&mut std::io::sink())
            .with_context(|| path.display().to_string())?;
        Ok(blob)
    }

    fn stream(&mut self, destination: &mut impl Write) -> Result<()> {
        self.file.rewind()?;
        let mut hash = Sha256::new();
        let mut bytes = [0; 64 * 1024];
        let mut total = 0;
        loop {
            let n = self.file.read(&mut bytes)?;
            if n == 0 {
                break;
            }
            total += n as u64;
            ensure!(total <= self.length, "input grew while copying");
            destination.write_all(&bytes[..n])?;
            hash.update(&bytes[..n]);
        }
        let actual: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        ensure!(
            total == self.length && actual == self.digest,
            "asset digest mismatch"
        );
        Ok(())
    }

    fn bytes(&mut self) -> Result<Vec<u8>> {
        let mut contents = Vec::new();
        self.stream(&mut contents)?;
        Ok(contents)
    }
}

fn licenses(inputs: &Value) -> Result<BTreeSet<String>> {
    let mut stack = vec![inputs];
    let mut names = BTreeSet::new();
    while let Some(record) = stack.pop() {
        match record {
            Value::Object(fields) => stack.extend(fields.values()),
            Value::Array(items) => stack.extend(items),
            _ => continue,
        }
        if record.get("license_path").is_none() && record.get("license_sha256").is_none() {
            continue;
        }
        let hash = record["license_sha256"]
            .as_str()
            .filter(|s| valid_sha(s))
            .context("invalid licence digest")?;
        let name = format!("{hash}.txt");
        ensure!(
            record["license_path"] == format!("../licenses/{name}"),
            "unexpected licence path"
        );
        names.insert(name);
    }
    Ok(names)
}

fn verify_bind(eyes: &[[f64; 4]; 2], bytes: &[u8]) -> Result<()> {
    ensure!(bytes.len() == 55 * 12, "invalid authored bind size");
    let pivots: Vec<_> = bytes
        .chunks_exact(12)
        .map(|p| {
            Vec3::from_array(std::array::from_fn(|i| {
                f32::from_le_bytes(p[4 * i..4 * i + 4].try_into().unwrap())
            }))
        })
        .collect();
    ensure!(
        pivots
            .iter()
            .all(|p| p.is_finite() && p.abs().max_element() < 3.)
            && (0.045..0.085).contains(&pivots[7].distance(pivots[8]))
            && pivots[7].x > pivots[8].x
            && pivots[10].x > pivots[29].x
            && pivots[47].x > pivots[51].x
            && pivots[7].y > pivots[10].y
            && pivots[10].y > pivots[47].y
            && pivots[47].y > pivots[48].y
            && pivots[48].y > pivots[49].y
            && pivots[51].y > pivots[52].y
            && pivots[52].y > pivots[53].y,
        "invalid authored rest"
    );
    for (eye, pivot) in eyes.iter().zip(&pivots[7..9]) {
        ensure!(
            Vec3::from_array([eye[0] as f32, eye[1] as f32, eye[2] as f32]).distance(*pivot)
                < 0.0001
                && (0.008..0.021).contains(&eye[3]),
            "eye does not match bind"
        );
    }
    Ok(())
}

fn verify_part(name: &str, blob: &mut Blob, part: &Value) -> Result<Vec<[u8; 4]>> {
    let mut header = [0; 16];
    blob.file.rewind()?;
    blob.file.read_exact(&mut header)?;
    let word = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap()) as u64;
    let (vertices, indices, deltas) = (word(4), word(8), word(12));
    ensure!(
        matches!(&header[..4], b"EOH1" | b"EOH2")
            && (3..=1_000_000).contains(&vertices)
            && (3..=6_000_000).contains(&indices)
            && indices.is_multiple_of(3)
            && deltas <= vertices * 8
            && blob.length == 16 + vertices * 52 + indices * 4 + deltas * 32
            && part["sha256"] == blob.digest
            && part["vertices"] == vertices
            && part["triangles"] == indices / 3
            && part["deltas"] == deltas,
        "invalid part record {name}"
    );
    if name != "head.eom" {
        return Ok(Vec::new());
    }
    ensure!(
        header.starts_with(b"EOH2"),
        "missing measured expression target"
    );
    let mut rows = vec![0; vertices as usize * 52];
    blob.file.read_exact(&mut rows)?;
    Ok(rows
        .chunks_exact(52)
        .map(|row| row[48..52].try_into().unwrap())
        .collect())
}

fn verify_record(
    actor: &Actor,
    target: &Target,
    fit: &Fit,
    proof: &Value,
) -> Result<(String, u64, u64)> {
    let input = &proof["inputs"];
    let src = &fit.source;
    let rest = &input["authored_rest"];
    let id = &input["identity"];
    ensure!(
        proof["name"] == actor.name
            && input["face"]["origin"] == actor.source
            && input["face"]["license"] == actor.license
            && input["body"]["license"] == actor.license,
        "actor does not match provenance"
    );
    for key in ["body", "face"] {
        for field in ["origin", "revision", "license", "license_path"] {
            ensure!(
                input[key][field]
                    .as_str()
                    .is_some_and(|s| !s.trim().is_empty()),
                "missing {key} {field}"
            );
        }
    }
    for (key, digest) in [
        ("/face/sha256", &src.head_dna),
        ("/body/sha256", &src.body_dna),
        ("/identity/outputs/0/sha256", &src.head_identity),
        ("/identity/outputs/1/sha256", &src.body_identity),
        ("/garment/items/shirt_and_shorts/sha256", &src.garment),
        ("/body/license_sha256", &fit.license_sha256),
        ("/face/license_sha256", &fit.license_sha256),
        (
            "/garment/items/shirt_and_shorts/license_sha256",
            &fit.license_sha256,
        ),
    ] {
        ensure!(
            valid_sha(digest) && input.pointer(key).and_then(Value::as_str) == Some(digest),
            "fit provenance mismatch at {key}"
        );
    }
    ensure!(
        id["outputs"][0]["name"] == "head.eom"
            && id["outputs"][1]["name"] == "body.eom"
            && rest.get("knees_sha256").map(|v| v.as_str()) == fit.knees_sha256.as_deref().map(Some)
            && rest["bind_sha256"] == fit.surfaces_sha256
            && rest["body_dna_sha256"] == src.body_dna
            && rest["head_sha256"] == src.head_identity
            && rest["body_sha256"] == src.body_identity
            && rest["creator"]["Body.dna"] == src.body_dna
            && actor.sha256["head.eom"] == src.head_identity
            && actor.sha256["body.eom"] == src.body_identity
            && input["scalp"]["sha256"] == actor.sha256["scalp.eohair"],
        "fit and surface binding mismatch"
    );
    let styles = &proof["styles"];
    let key = |field: &str, kind: &str| -> Result<String> {
        let i = styles[field]
            .as_u64()
            .filter(|&n| n < 8)
            .context("invalid fitted style")?;
        Ok(format!("{kind}-{i}"))
    };
    ensure!(
        target.head == "head-1"
            && target.body == "body-1"
            && target.grooms == [key("hair", "hair")?, key("hair_alt", "hair")?]
            && target.garments == [key("outfit", "outfit")?, key("outfit_alt", "outfit")?]
            && target.footwear == key("shoes", "shoes")?
            && target.grooms[0] != target.grooms[1]
            && target.garments[0] != target.garments[1],
        "inconsistent source collection"
    );
    Ok((
        id["generator_sha256"]
            .as_str()
            .filter(|s| valid_sha(s))
            .context("invalid identity generator")?
            .into(),
        id["seed"].as_u64().context("missing identity seed")?,
        id["identity"].as_u64().context("missing identity")?,
    ))
}

struct Study {
    actor: Actor,
    target: Target,
    fit: Fit,
    pivots: Vec<[f64; 3]>,
    identity: (String, u64, u64),
    files: BTreeMap<String, Blob>,
    licenses: BTreeMap<String, Blob>,
    surface: Blob,
    knees: Option<Blob>,
    license: Blob,
}

impl Study {
    fn read(base: &Path, entry: &Entry) -> Result<Self> {
        ensure!(
            entry
                .root
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
                && !entry.root.as_os_str().is_empty()
                && !entry.root.to_string_lossy().contains(':'),
            "study root must be a relative path without traversal"
        );
        let hair: PortraitHair = entry.hair.parse()?;
        ensure!(
            !matches!(hair, PortraitHair::All | PortraitHair::Varied) && entry.outfit < 2,
            "expected a fixed hair style and outfit 0 or 1"
        );
        let root = base.join(&entry.root);
        let actor_dir = root.join("actor");
        let dir = actor_dir.join("1");
        let license_dir = actor_dir.join("licenses");
        let fit_dir = root.join("fit");
        for d in [&dir, &license_dir, &fit_dir] {
            directory(d)?;
        }
        let manifest = read_small(&actor_dir.join("cast.json"), 256 << 10)?;
        let mut cast: Cast = serde_json::from_slice(&manifest)?;
        ensure!(
            cast.version == 1
                && cast.actors.len() == 1
                && cast.pivots.len() == 55
                && cast
                    .pivots
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite() && v.abs() < 3.)
                && cast.collection.version == 1
                && cast.collection.looks_per_target == 1
                && cast.collection.targets.len() == 1,
            "expected a singleton portrait"
        );
        let actor = cast.actors.pop().unwrap();
        let target = cast.collection.targets.pop().unwrap();
        ensure!(
            !actor.name.trim().is_empty()
                && actor.name.len() <= 48
                && actor
                    .name
                    .chars()
                    .all(|c| c.is_alphanumeric() || "-_ ".contains(c))
                && !actor.source.trim().is_empty()
                && !actor.license.trim().is_empty()
                && actor.male == actor.hero.male
                && actor.hero.res == 4096
                && actor.hero.body_res == 2048
                && actor.hero.iris < 8
                && actor.hero.hair_rgb.iter().all(|v| (0.0..=1.).contains(v)),
            "invalid or incompatible portrait"
        );
        let [x, y, z, height] = actor.hero.head_center;
        ensure!(
            x.abs() < 0.15
                && (1.1..2.4).contains(&y)
                && z.abs() < 0.3
                && (0.14..0.34).contains(&height)
                && actor.hero.eyes.iter().all(|&[x, y, z, _]| x.abs() < 0.12
                    && (1.1..2.4).contains(&y)
                    && z.abs() < 0.3),
            "invalid head frame"
        );
        let fit: Fit = serde_json::from_slice(&read_small(&fit_dir.join("fit.json"), 16 << 10)?)?;
        ensure!(
            fit.version == if fit.knees_sha256.is_some() { 3 } else { 2 }
                && fit.counts == [0; 3]
                && fit.cast_sha256 == sha(&manifest)
                && !fit.attribution.trim().is_empty(),
            "fit belongs to a different cast"
        );
        ensure!(
            PARTS
                .iter()
                .chain(&REQUIRED)
                .all(|name| actor.sha256.contains_key(*name))
                && actor.sha256.contains_key("hair.bc3")
                    == actor.sha256.contains_key("hair_aux.bc3"),
            "incomplete fitted inventory"
        );
        let mut files = BTreeMap::new();
        for (name, digest) in &actor.sha256 {
            let size = match name.as_str() {
                "head.bc3" | "head.bc5" | "skin.bc3" | "motion.bc5" => 22_369_616,
                "body.bc3" | "body.bc5" | "hair.bc3" | "hair_aux.bc3" => 5_592_400,
                "crowd.rgba" => 786_432,
                "scalp.eohair" => 32_195_304,
                "expressions.eoa" => 16 << 20,
                "provenance.json" => 4 << 20,
                part if PARTS.contains(&part) => 128 << 20,
                _ => anyhow::bail!("unsupported portrait file {name}"),
            };
            let blob = Blob::open(&dir.join(name), digest, size)?;
            if !matches!(name.as_str(), "expressions.eoa" | "provenance.json")
                && !PARTS.contains(&name.as_str())
            {
                ensure!(blob.length == size, "invalid texture or scalp size {name}");
            }
            files.insert(name.clone(), blob);
        }
        let proof: Value =
            serde_json::from_slice(&files.get_mut("provenance.json").unwrap().bytes()?)?;
        let identity = verify_record(&actor, &target, &fit, &proof)?;
        let profile = if actor.male { "masculine" } else { "feminine" };
        ensure!(
            proof["inputs"]["authored_rest"]["control_profile"] == profile,
            "body profile mismatch"
        );
        ensure!(
            proof["parts"]
                .as_object()
                .is_some_and(|m| m.len() == PARTS.len()),
            "invalid part table"
        );
        let mut roles = Vec::new();
        for name in PARTS {
            let part = verify_part(name, files.get_mut(name).unwrap(), &proof["parts"][name])?;
            if name == "head.eom" {
                roles = part;
            }
        }
        let samples = Samples::decode(
            &files.get_mut("expressions.eoa").unwrap().bytes()?,
            &fit.source.head_dna,
            &fit.source.head_identity,
            roles.len(),
        )?;
        samples.validate_head(&roles)?;
        let mut surface = Blob::open(&fit_dir.join("surface.bin"), &fit.surfaces_sha256, 55 * 12)?;
        verify_bind(&actor.hero.eyes, &surface.bytes()?)?;
        let knees = fit.knees_sha256.as_deref().map(|digest| {
            Blob::open(&fit_dir.join("knees.bin"), digest, 256 << 10)
        }).transpose()?;
        let license = Blob::open(&fit_dir.join("LICENSE.txt"), &fit.license_sha256, 4 << 20)?;
        let mut notices = BTreeMap::new();
        for name in licenses(&proof["inputs"])? {
            let hash = name.strip_suffix(".txt").unwrap();
            let file = Blob::open(&license_dir.join(&name), hash, 4 << 20)?;
            notices.insert(name, file);
        }
        ensure!(
            notices.contains_key(&format!("{}.txt", fit.license_sha256)),
            "missing fit licence"
        );
        Ok(Self {
            actor,
            target,
            fit,
            pivots: cast.pivots,
            identity,
            files,
            licenses: notices,
            surface,
            knees,
            license,
        })
    }
}

// Only paths we created ourselves are eligible for rollback. Never replace
// a previous cook or recursively delete an existing directory.
#[derive(Default)]
struct Output {
    files: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
}

impl Output {
    fn dir(&mut self, path: &Path) -> Result<()> {
        fs::create_dir(path).with_context(|| format!("creating {}", path.display()))?;
        self.dirs.push(path.to_owned());
        Ok(())
    }

    fn file(&mut self, path: &Path) -> Result<File> {
        let file =
            File::create_new(path).with_context(|| format!("creating {}", path.display()))?;
        self.files.push(path.to_owned());
        Ok(file)
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        for path in self.files.iter().rev() {
            if path
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && ordinary(&m))
            {
                let _ = fs::remove_file(path);
            }
        }
        for path in self.dirs.iter().rev() {
            if path
                .symlink_metadata()
                .is_ok_and(|m| m.is_dir() && ordinary(&m))
            {
                let _ = fs::remove_dir(path);
            }
        }
    }
}

fn assemble(base: &Path, entries: &[Entry], destination: &Path) -> Result<()> {
    ensure!(
        (2..=8).contains(&entries.len()),
        "expected two to eight portraits"
    );
    ensure!(
        destination.file_name().is_some()
            && !destination
                .components()
                .any(|c| matches!(c, Component::ParentDir)),
        "invalid destination"
    );
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    directory(parent)?;
    ensure!(
        matches!(destination.symlink_metadata(),Err(e) if e.kind()==std::io::ErrorKind::NotFound),
        "destination already exists or cannot be inspected"
    );

    let mut roots = BTreeSet::new();
    let mut names = BTreeSet::new();
    let mut heads = BTreeSet::new();
    let mut identities = BTreeSet::new();
    let mut studies: Vec<Study> = Vec::new();
    for entry in entries {
        ensure!(roots.insert(&entry.root), "duplicate study root");
        let study = Study::read(base, entry)
            .with_context(|| format!("checking {}", entry.root.display()))?;
        ensure!(
            names.insert(study.actor.name.clone())
                && heads.insert(study.fit.source.head_identity.clone())
                && identities.insert(study.identity.clone()),
            "duplicate actor or fitted face"
        );
        if let Some(first) = studies.first() {
            ensure!(
                first.pivots == study.pivots,
                "different reference skeletons"
            );
            for name in ["motion.bc5", "hair.bc3"] {
                ensure!(
                    first.files.contains_key(name) == study.files.contains_key(name),
                    "incompatible texture layers"
                );
            }
        }
        studies.push(study);
    }

    let mut instances = Vec::new();
    let mut instance_names = BTreeSet::new();
    for (i, (study, entry)) in studies.iter_mut().zip(entries).enumerate() {
        let target = &mut study.target;
        target.head = format!("head-{}", i + 1);
        target.body = format!("body-{}", i + 1);
        let mut name = study.actor.name.replace(' ', "-");
        if !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
            || !instance_names.insert(name.clone())
        {
            name = target.head.clone();
            ensure!(
                instance_names.insert(name.clone()),
                "conflicting instance name"
            );
        }
        instances.push(json!({
            "name":name,
            "head":target.head,
            "body":target.body,
            "hair":target.grooms[0],
            "outfits":[target.garments[entry.outfit],target.footwear]
        }));
    }
    let cast = json_bytes(&json!({
        "version":2, "pivots":studies[0].pivots,
        "actors":studies.iter().map(|s| &s.actor).collect::<Vec<_>>(),
        "collection":{
            "version":1,
            "targets":studies.iter().map(|s| &s.target).collect::<Vec<_>>(),
            "instances":instances
        }
    }))?;
    let digest = sha(&cast);
    let mut index = Vec::new();
    let mut fits = Vec::new();
    for (study, entry) in studies.iter_mut().zip(entries) {
        study.fit.cast_sha256 = digest.clone();
        let fit = json_bytes(&study.fit)?;
        index.push(json!({"fit_sha256":sha(&fit),"hair":entry.hair}));
        fits.push(fit);
    }
    let manifest = json_bytes(&json!({"version":3,"cast_sha256":digest,"targets":index}))?;

    let mut output = Output::default();
    let actor = destination.join("actor");
    let fit = destination.join("fit");
    let notices = actor.join("licenses");
    for dir in [destination, &actor, &fit, &notices] {
        output.dir(dir)?;
    }
    let mut written = BTreeSet::new();
    for (i, study) in studies.iter_mut().enumerate() {
        let root = actor.join((i + 1).to_string());
        let rest = fit.join((i + 1).to_string());
        output.dir(&root)?;
        output.dir(&rest)?;
        for (name, blob) in &mut study.files {
            blob.stream(&mut output.file(&root.join(name))?)?;
        }
        for (name, blob) in &mut study.licenses {
            if written.insert(name.clone()) {
                blob.stream(&mut output.file(&notices.join(name))?)?;
            }
        }
        study
            .license
            .stream(&mut output.file(&rest.join("LICENSE.txt"))?)?;
        study
            .surface
            .stream(&mut output.file(&rest.join("surface.bin"))?)?;
        if let Some(knees) = &mut study.knees {
            knees.stream(&mut output.file(&rest.join("knees.bin"))?)?;
        }
        output.file(&rest.join("fit.json"))?.write_all(&fits[i])?;
    }
    output.file(&fit.join("fit.json"))?.write_all(&manifest)?;
    output.file(&actor.join("cast.json"))?.write_all(&cast)?;
    output.files.clear();
    output.dirs.clear();
    println!(
        "{} portraits, cast {}, fit index {}",
        entries.len(),
        digest,
        sha(&manifest)
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [recipe, destination] = args.as_slice() else {
        anyhow::bail!("usage: assemble_portraits RECIPE.json NEW_DIRECTORY")
    };
    let base = recipe
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    directory(base)?;
    let entries: Vec<Entry> = serde_json::from_slice(&read_small(recipe, 64 << 10)?)?;
    assemble(base, &entries, destination)
}
