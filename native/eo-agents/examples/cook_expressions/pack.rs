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
        include_str!("ribbons.rs"),
        include_str!("scalp.rs"),
        include_str!("physique.rs"),
        include_str!("pigment.rs"),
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

pub struct Original {
    pub source: String,
    pub target: String,
    pub head: Vec<u8>,
    actor: PathBuf,
    fit: PathBuf,
    pub cast: Value,
    pub rest: Value,
    pub proof: Value,
    pub updated: BTreeMap<String, Vec<u8>>,
    pub new_bind: Option<Vec<u8>>,
}

impl Original {
    pub fn open(actor: &Path, fit: &Path, dna: &[u8]) -> Result<Self> {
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
            !files.contains_key(expressions::FILE),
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
        let source = sha(dna);
        ensure!(
            proof["inputs"]["face"]["sha256"] == source,
            "face DNA does not match actor"
        );
        let head = verified(&dir.join("head.eom"), &files["head.eom"], 128 << 20)?;
        let target = sha(&head);
        let rest: Value = serde_json::from_slice(&read(&fit.join("fit.json"), 4 << 20)?)?;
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
            proof,
            updated: BTreeMap::new(),
            new_bind: None,
        })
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

    pub fn export(mut self, out: &Path, actions: &[u8]) -> Result<()> {
        let target = out.join("actor");
        let output = target.join("1");
        let fit = out.join("fit");
        let license = target.join("licenses");
        fs::create_dir(out)?;
        for dir in [&target, &output, &fit, &license] {
            fs::create_dir(dir)?;
        }
        ensure!(sha(&self.head) == self.target, "stale fitted head");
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
                *digest = Value::from(sha(&bytes));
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
        write(&output.join(expressions::FILE), actions)?;
        files.insert(expressions::FILE.into(), Value::from(sha(actions)));
        let cast = json(&self.cast)?;
        self.rest["cast_sha256"] = Value::from(sha(&cast));
        write(&fit.join("fit.json"), &json(&self.rest)?)?;
        write(&target.join("cast.json"), &cast)?;
        println!("private cast={} path={}", sha(&cast), out.display());
        Ok(())
    }
}
