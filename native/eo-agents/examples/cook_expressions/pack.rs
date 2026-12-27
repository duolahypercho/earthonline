// SPDX-License-Identifier: Apache-2.0
//! The transfer pack is immutable. Only publish a new cast after verifying
//! the input bindings and copying the checked data and licence files.
use anyhow::{Context, Result, ensure};
use eo_agents::library::metahuman::expressions;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Identify the cooker source independently of the path on the authoring machine.
pub fn cooker_sha() -> String {
    let mut hash = Sha256::new();
    for data in [
        include_str!("main.rs"),
        include_str!("pack.rs"),
        include_str!("mapping.rs"),
        include_str!("mouth.rs"),
        include_str!("exposure.rs"),
        include_str!("pairs.rs"),
        include_str!("ribbons.rs"),
        include_str!("scalp.rs"),
        include_str!("physique.rs"),
        include_str!("pigment.rs"),
        include_str!("lip_transfer.rs"),
        include_str!("feather.rs"),
        include_str!("../../src/dna/identity/detail.rs"),
        include_str!("../../src/dna/identity/transfer.rs"),
        include_str!("../../src/dna/identity/pca.rs"),
        include_str!("points.rs"),
        include_str!("dye.rs"),
        include_str!("iris.rs"),
        include_str!("physique/cloth.rs"),
        include_str!("physique/mesh.rs"),
        include_str!("physique/shoes.rs"),
        include_str!("surface.rs"),
        include_str!("variant.rs"),
        include_str!("blink.rs"),
        include_str!("../face_input/mod.rs"),
    ] {
        let s = data.replace("\r\n", "\n");
        hash.update((s.len() as u64).to_le_bytes());
        hash.update(s.as_bytes());
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn read(path: &Path, cap: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    ensure!(
        path.symlink_metadata()?.is_file(),
        "expected a regular file"
    );
    fs::File::open(path)?
        .take(cap as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= cap,
        "{} exceeds the source limit",
        path.display()
    );
    Ok(bytes)
}

fn write(path: &Path, bytes: &[u8]) -> Result<()> {
    fs::File::create_new(path)?.write_all(bytes)?;
    Ok(())
}

pub fn json(data: &Value) -> Result<Vec<u8>> {
    let mut b = serde_json::to_vec_pretty(data)?;
    b.push(b'\n');
    Ok(b)
}

fn verified(path: &Path, expected: &Value, cap: usize) -> Result<Vec<u8>> {
    let bytes = read(path, cap)?;
    ensure!(
        expected == &sha(&bytes),
        "wrong digest for {}",
        path.display()
    );
    Ok(bytes)
}

// A material-only edit must preserve the original numeric lexemes. The
// shared serde_json build can round a decimal through f64 by one ULP.
// Replace only an unambiguous registered value and check the complete
// resulting document against the independently updated structured value.
fn replace_exact(text: &mut String, old: &str, new: &str) -> Result<()> {
    ensure!(
        text.matches(old).count() == 1,
        "ambiguous material-only binding"
    );
    *text = text.replacen(old, new, 1);
    Ok(())
}

fn checked_json(text: String, expected: &Value) -> Result<Vec<u8>> {
    ensure!(
        serde_json::from_str::<Value>(&text)? == *expected,
        "unexpected manifest edit"
    );
    Ok(text.into_bytes())
}

pub struct Original {
    pub source: String,
    pub target: String,
    pub head: Vec<u8>,
    actor: PathBuf,
    fit: PathBuf,
    pub cast: Value,
    pub rest: Value,
    pub fit_sha256: String,
    pub proof: Value,
    pub updated: BTreeMap<String, Vec<u8>>,
    pub new_bind: Option<Vec<u8>>,
    new_knees: Option<Vec<u8>>,
}

impl Original {
    pub fn open(actor: &Path, fit: &Path, dna: &[u8]) -> Result<Self> {
        Self::open_checked(actor, fit, Some(dna))
    }

    // Material-only authoring preserves the existing rig and sampled actions.
    // Bind the supplied cast and fit in iris::apply before any publication.
    pub fn open_material(actor: &Path, fit: &Path) -> Result<Self> {
        let original = Self::open_checked(actor, fit, None)?;
        let input = &original.proof["inputs"];
        let files = &original.cast["actors"][0]["sha256"];
        let rest = &original.rest;
        ensure!(
            rest["counts"] == serde_json::json!([0, 0, 0])
                && rest["source"]["head_dna"] == original.source
                && rest["source"]["body_identity"] == files["body.eom"]
                && input["authored_rest"]["body_sha256"] == files["body.eom"]
                && input["authored_rest"]["bind_sha256"] == rest["surfaces_sha256"]
                && input["identity"]["outputs"][1]["sha256"] == files["body.eom"]
                && match rest["version"].as_u64() {
                    Some(2) => rest.get("knees_sha256").is_none(),
                    Some(3) =>
                        rest["knees_sha256"].is_string()
                            && input["authored_rest"]["knees_sha256"] == rest["knees_sha256"],
                    _ => false,
                },
            "unregistered material-only fit"
        );
        let record = &input["expression_samples"];
        if files.get(expressions::FILE).is_some() {
            ensure!(
                record["source"] == original.source
                    && record["target"] == original.target
                    && record["sha256"] == files[expressions::FILE],
                "stale expression binding"
            );
            let bytes = original.part(expressions::FILE)?;
            let count = original.proof["parts"]["head.eom"]["vertices"]
                .as_u64()
                .context("head vertices")?;
            expressions::Samples::decode(
                &bytes,
                &original.source,
                &original.target,
                usize::try_from(count)?,
            )?;
        } else {
            ensure!(record.is_null(), "missing sampled expressions");
        }
        Ok(original)
    }

    fn open_checked(actor: &Path, fit: &Path, dna: Option<&[u8]>) -> Result<Self> {
        let bytes = read(&actor.join("cast.json"), 4 << 20)?;
        let cast: Value = serde_json::from_slice(&bytes)?;
        ensure!(
            cast["actors"].as_array().is_some_and(|v| v.len() == 1)
                && cast["collection"].is_object()
                && cast["actors"][0]["hero"].is_object(),
            "expected one fitted portrait"
        );
        let files = cast["actors"][0]["sha256"]
            .as_object()
            .context("missing actor digests")?;
        ensure!(
            dna.is_none() || !files.contains_key(expressions::FILE),
            "cast is already sampled"
        );
        ensure!(
            files.contains_key("head.eom") && files.contains_key("provenance.json"),
            "incomplete actor"
        );
        let dir = actor.join("1");
        let proof: Value = serde_json::from_slice(&verified(
            &dir.join("provenance.json"),
            &files["provenance.json"],
            4 << 20,
        )?)?;
        let source = proof["inputs"]["face"]["sha256"]
            .as_str()
            .context("face digest")?
            .to_owned();
        ensure!(
            dna.is_none_or(|bytes| sha(bytes) == source),
            "face DNA does not match actor"
        );
        let head = verified(&dir.join("head.eom"), &files["head.eom"], 128 << 20)?;
        let target = sha(&head);
        let fit_bytes = read(&fit.join("fit.json"), 4 << 20)?;
        let rest: Value = serde_json::from_slice(&fit_bytes)?;
        ensure!(
            rest["cast_sha256"] == sha(&bytes),
            "fit belongs to a different cast"
        );
        Ok(Self {
            source,
            target,
            head,
            actor: actor.into(),
            fit: fit.into(),
            cast,
            rest,
            fit_sha256: sha(&fit_bytes),
            proof,
            updated: BTreeMap::new(),
            new_bind: None,
            new_knees: None,
        })
    }

    pub fn verify_notice(&self, expected: &Value) -> Result<()> {
        let digest = expected.as_str().context("missing source license")?;
        ensure!(digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()), "bad notice digest");
        let path = self.actor.join("licenses").join(format!("{digest}.txt"));
        verified(&path, expected, 4 << 20)?;
        Ok(())
    }

    pub fn part(&self, name: &str) -> Result<Vec<u8>> {
        let hash = self.cast["actors"][0]["sha256"]
            .get(name)
            .context("missing input part")?;
        verified(&self.actor.join("1").join(name), hash, 128 << 20)
    }

    pub fn bind(&self) -> Result<Vec<u8>> {
        let bytes = verified(
            &self.fit.join("surface.bin"),
            &self.rest["surfaces_sha256"],
            55 * 12,
        )?;
        ensure!(
            self.rest["version"] == 2
                && self.rest["counts"] == serde_json::json!([0, 0, 0])
                && bytes.len() == 55 * 12
                && self.rest["source"]["head_identity"] == self.target
                && self.proof["inputs"]["authored_rest"]["bind_sha256"]
                    == self.rest["surfaces_sha256"],
            "identity edits require a registered version 2 fit"
        );
        Ok(bytes)
    }

    /// Authoring-only source DNA. Keep the complete solve out of the game
    /// package and verify the serialized helper response before publication.
    pub fn author_knees(&mut self, body_dna: &[u8], bind: &[glam::Vec3; 55],
                        centres: Option<&[glam::Vec3]>) -> Result<()> {
        use eo_agents::dna::knee::Knees;
        let digest = sha(body_dna);
        ensure!(self.rest["source"]["body_dna"] == digest
            && self.proof["inputs"]["authored_rest"]["creator"]["Body.dna"] == digest,
            "body DNA does not match the authored study");
        let original = self.part("body.eom")?;
        let fitted = self.updated.get("body.eom").unwrap_or(&original);
        let rest = self.body_bind()?;
        let data = Knees::author(body_dna, &original, &rest, fitted, bind, centres)?.encode()?;
        let loaded = Knees::decode(&data, fitted, bind)?;
        let count = loaded.weights().iter().flatten().count();
        ensure!(count > 0, "missing live knee weights");
        eprintln!("registered {count} live knee weights in {} bytes", data.len());
        self.new_knees = Some(data);
        Ok(())
    }

    pub fn body_bind(&self) -> Result<[glam::Vec3; 55]> {
        let bytes = self.bind()?;
        Ok(std::array::from_fn(|i| crate::surface::xyz(&bytes[i * 12..])))
    }

    /// A new corrective payload has the same fitted identity and neutral
    /// surface but a new head digest. Rebind all references before sampling.
    /// A measured fit names the pre-export identity. Changing the exported
    /// head there would break surface correspondence. Only a registered
    /// rest fit names the exact head on which we can edit existing rows.
    pub fn registered_head(&self) -> Result<bool> {
        let input = &self.proof["inputs"];
        let authored = input.get("authored_rest").is_some();
        ensure!(
            self.rest["version"] == if authored { 2 } else { 1 }
                && self.rest.get("knees_sha256").is_none()
                && self.rest["source"]["head_dna"] == self.source
                && self.rest["source"]["head_identity"].as_str().is_some()
                && self.rest["source"]["head_identity"] == input["identity"]["outputs"][0]["sha256"]
                && self.proof["parts"]["head.eom"]["sha256"] == self.target
                && (!authored || (self.rest["source"]["head_identity"] == self.target
                    && input["authored_rest"]["head_sha256"] == self.target)),
            "inconsistent measured or registered head"
        );
        Ok(authored)
    }

    pub fn record_smile(&mut self, mut report: Value) -> Result<()> {
        let input = &self.proof["inputs"];
        let old = &self.target;
        ensure!(
            self.rest["version"] == 2
                && self.rest["source"]["head_identity"] == *old
                && self.proof["parts"]["head.eom"]["sha256"] == *old
                && input["identity"]["outputs"][0]["sha256"] == *old
                && input["authored_rest"]["head_sha256"] == *old
                && input["authored_rest"].get("smile_repair").is_none(),
            "inconsistent fitted smile binding"
        );
        report["source_head"] = Value::from(old.as_str());
        report["cooker_sha256"] = Value::from(cooker_sha());
        self.target = sha(&self.head);
        ensure!(self.target != report["source_head"], "empty smile repair");
        let digest = Value::from(self.target.as_str());
        self.rest["source"]["head_identity"] = digest.clone();
        self.proof["parts"]["head.eom"]["sha256"] = digest.clone();
        let input = &mut self.proof["inputs"];
        input["identity"]["outputs"][0]["sha256"] = digest.clone();
        input["authored_rest"]["head_sha256"] = digest;
        input["authored_rest"]["smile_repair"] = report;
        self.updated.insert("provenance.json".into(), json(&self.proof)?);
        Ok(())
    }

    pub fn export(self, out: &Path, actions: &[u8]) -> Result<()> {
        self.publish(out, Some(actions))
    }

    pub fn export_material(mut self, out: &Path) -> Result<()> {
        let record = self.proof["inputs"]
            .get_mut("iris_adaptation")
            .context("missing material edit")?;
        record["target_head_sha256"] = Value::from(self.target.clone());
        let mut text = String::from_utf8(self.part("provenance.json")?)?;
        let original: Value = serde_json::from_str(&text)?;
        for field in ["/changes", "/inputs/portrait/eyes"] {
            let old = original
                .pointer(field)
                .context("missing source description")?;
            let new = self
                .proof
                .pointer(field)
                .context("missing material description")?;
            replace_exact(
                &mut text,
                &serde_json::to_string(old)?,
                &serde_json::to_string(new)?,
            )?;
        }
        let key = "\n  \"inputs\": {";
        let report = serde_json::to_string_pretty(&self.proof["inputs"]["iris_adaptation"])?;
        replace_exact(
            &mut text,
            key,
            &format!("{key}\n    \"iris_adaptation\": {report},"),
        )?;
        // Compare the emitted report in its parsed form. Original numeric
        // fields stay in the source document untouched.
        self.proof["inputs"]["iris_adaptation"] = serde_json::from_str(&report)?;
        self.updated
            .insert("provenance.json".into(), checked_json(text, &self.proof)?);
        self.publish(out, None)
    }

    fn publish(mut self, out: &Path, actions: Option<&[u8]>) -> Result<()> {
        let target = out.join("actor");
        let output = target.join("1");
        let fit = out.join("fit");
        let license = target.join("licenses");
        fs::create_dir(out)?;
        for dir in [&target, &output, &fit, &license] {
            fs::create_dir(dir)?;
        }
        ensure!(sha(&self.head) == self.target, "stale fitted head");
        if let Some(data) = self.new_knees.take() {
            let digest = Value::from(sha(&data));
            self.rest["version"] = 3.into();
            self.rest["knees_sha256"] = digest.clone();
            self.proof["inputs"]["authored_rest"]["knees_sha256"] = digest;
            write(&fit.join("knees.bin"), &data)?;
        } else if let Some(digest) = self.rest.get("knees_sha256") {
            let bytes = verified(&self.fit.join("knees.bin"), digest, 128 << 20)?;
            write(&fit.join("knees.bin"), &bytes)?;
        }
        if let Some(actions) = actions {
            if let Some(record) = self.proof["inputs"].get_mut("iris_adaptation") {
                record["target_head_sha256"] = Value::from(self.target.clone());
            }
            // Keep the sampled control ranges with the private output. A
            // unit channel in the player can represent less travel in the rig.
            let channels: Vec<_> = expressions::ACTIONS
                .iter()
                .map(|&key| {
                    serde_json::json!({
                        "key": key, "raw": crate::control_names(key),
                        "strength": crate::sample_strength(key),
                    })
                })
                .collect();
            self.proof["inputs"]["expression_samples"] = serde_json::json!({
                "sha256": sha(actions), "source": self.source, "target": self.target,
                "cooker_sha256": cooker_sha(), "channels": channels,
            });
            self.updated
                .insert("provenance.json".into(), json(&self.proof)?);
        }
        let mut cast_text = if actions.is_none() {
            Some(String::from_utf8(verified(
                &self.actor.join("cast.json"),
                &self.rest["cast_sha256"],
                4 << 20,
            )?)?)
        } else {
            None
        };
        self.updated.insert("head.eom".into(), self.head);
        let files = self.cast["actors"][0]["sha256"]
            .as_object_mut()
            .context("missing digest table")?;
        for (name, digest) in files.iter_mut() {
            ensure!(
                name.is_ascii()
                    && !name.starts_with('.')
                    && !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')),
                "invalid source filename"
            );
            let data = if let Some(bytes) = self.updated.remove(name) {
                let next = sha(&bytes);
                if let Some(text) = &mut cast_text {
                    let previous = digest.as_str().context("missing previous digest")?;
                    if previous != next {
                        replace_exact(text, previous, &next)?;
                    }
                }
                *digest = Value::from(next);
                bytes
            } else {
                verified(&self.actor.join("1").join(name), digest, 128 << 20)?
            };
            write(&output.join(name), &data)?;
        }
        ensure!(self.updated.is_empty(), "unregistered changed part");
        for entry in fs::read_dir(self.actor.join("licenses"))? {
            let entry = entry?;
            let path = entry.path();
            let expected = path
                .file_stem()
                .and_then(|s| s.to_str())
                .context("license name")?;
            ensure!(
                path.extension().is_some_and(|s| s == "txt"),
                "license extension"
            );
            let bytes = verified(&path, &Value::from(expected), 4 << 20)?;
            write(&license.join(entry.file_name()), &bytes)?;
        }
        for (file, key) in [
            ("LICENSE.txt", "license_sha256"),
            ("surface.bin", "surfaces_sha256"),
        ] {
            let data = if file == "surface.bin"
                && let Some(bytes) = self.new_bind.take()
            {
                ensure!(sha(&bytes) == self.rest[key], "stale authored bind");
                bytes
            } else {
                verified(&self.fit.join(file), &self.rest[key], 128 << 20)?
            };
            write(&fit.join(file), &data)?;
        }
        if self.fit.join("PROVENANCE.json").try_exists()? {
            write(
                &fit.join("PROVENANCE.json"),
                &read(&self.fit.join("PROVENANCE.json"), 4 << 20)?,
            )?;
        }
        if let Some(actions) = actions {
            write(&output.join(expressions::FILE), actions)?;
            files.insert(expressions::FILE.into(), Value::from(sha(actions)));
        }
        let old_cast = self.rest["cast_sha256"]
            .as_str()
            .context("missing source cast")?
            .to_owned();
        let cast = match cast_text {
            Some(text) => checked_json(text, &self.cast)?,
            None => json(&self.cast)?,
        };
        let next_cast = sha(&cast);
        self.rest["cast_sha256"] = Value::from(next_cast.clone());
        let fit_bytes = if actions.is_none() {
            let mut text = String::from_utf8(verified(
                &self.fit.join("fit.json"),
                &Value::from(self.fit_sha256),
                4 << 20,
            )?)?;
            replace_exact(&mut text, &old_cast, &next_cast)?;
            checked_json(text, &self.rest)?
        } else {
            json(&self.rest)?
        };
        write(&fit.join("fit.json"), &fit_bytes)?;
        write(&target.join("cast.json"), &cast)?;
        println!("private cast={} path={}", sha(&cast), out.display());
        Ok(())
    }
}
