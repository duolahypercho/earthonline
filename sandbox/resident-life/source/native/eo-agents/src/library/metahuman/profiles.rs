// SPDX-License-Identifier: Apache-2.0
//! Multiple separately fitted people in the existing resident pool.
//! Keep each source cook intact, including its licence and hash table.
use super::*;
use crate::pose_pool::actor_retarget::ActorRest;
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
pub(super) struct Measurement {
    pub(super) rest: Box<ActorRest>,
    pub(super) sources: Vec<u32>,
    pub(super) crown: f32,
    pub(super) portrait: Option<MeasuredPortrait>,
}

impl Measurement {
    pub(super) fn take(part: &mut Installed, portrait: Option<MeasuredPortrait>) -> Result<Self> {
        Ok(Self {
            rest: part.rest.take().context("missing fitted bind")?,
            sources: part.lod1_sources.take().context("missing measured surface correspondence")?,
            crown: part.crown_y.context("missing measured head")?,
            portrait,
        })
    }
}

/// Every measured actor contributes a distinct groom and a compatible
/// layer to each texture array. The slot here is the zero-based HD layer.
pub(super) fn check_layers(
    lib: &Library, slot: usize, first_groom: usize, layers: &mut Option<[usize; 8]>,
) -> Result<()> {
    ensure!(
        lib.hd_heads.len() == slot + 1 && lib.strand_grooms.len() == first_groom + 1,
        "each resident must supply its own HD maps and groom"
    );
    let groom = &lib.strand_grooms[first_groom].id;
    ensure!(
        !lib.strand_grooms[..first_groom].iter().any(|g| &g.id == groom),
        "duplicate resident groom key {groom}"
    );
    let maps = &lib.hd_heads[slot];
    let layout = [
        maps.head_albedo_bc3.len(), maps.head_normal_bc5.len(),
        maps.body_albedo_bc3.len(), maps.body_normal_bc5.len(),
        maps.hair_albedo_bc3.len(), maps.hair_aux_bc3.len(),
        maps.skin_aux_bc3.len(), maps.wrinkle_normal_bc5.len(),
    ];
    ensure!(layers.get_or_insert(layout) == &layout, "incompatible resident texture arrays");
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Resident {
    actor_sha256: String,
    fit_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Roster {
    version: u32,
    residents: Vec<Resident>,
    #[serde(default)]
    compact_sha256: Option<String>,
    #[serde(default)]
    expression_source_sha256: Option<String>,
}

fn roster(bytes: &[u8]) -> Result<Roster> {
    let manifest: Roster = serde_json::from_slice(bytes).context("measured resident collection")?;
    ensure!(
        manifest.version == 1 && (1..=8).contains(&manifest.residents.len()),
        "expected 1 to 8 fitted residents"
    );
    ensure!(
        manifest.compact_sha256.as_deref().is_none_or(valid_sha256),
        "invalid compact fingerprint"
    );
    if let Some(key) = &manifest.expression_source_sha256 {
        ensure!(
            manifest.compact_sha256.is_some() && manifest.residents.iter().any(|r| &r.actor_sha256 == key),
            "expression transfer requires a pinned source and a compact pack"
        );
    }
    let mut seen = BTreeSet::new();
    for person in &manifest.residents {
        ensure!(
            valid_sha256(&person.actor_sha256) && valid_sha256(&person.fit_sha256),
            "invalid resident fingerprint"
        );
        ensure!(
            seen.insert(person.actor_sha256.to_ascii_lowercase()),
            "duplicate fitted resident"
        );
    }
    Ok(manifest)
}

/// Verify the pinned bytes before cooking. Only the complete, head-only
/// collection can follow the measured prefix. Its own registry checks every
/// head / body pair, and its regular importer still owns all asset validation.
fn compact(bytes: &[u8], expected: &str) -> Result<Cast> {
    ensure!(hex_digest(bytes) == expected, "compact cast does not match its collection");
    let cast: Cast = serde_json::from_slice(bytes).context("compact cast.json")?;
    let collection = cast.collection.as_ref().context("missing compact collection")?;
    let registry = collection.build(&cast.actors)?;
    ensure!(
        cast.version == 1 && cast.actors.len() == 8 && registry.len() == 32,
        "expected 8 compact targets and 32 looks"
    );
    ensure!(
        cast.actors.iter().all(|actor| {
            actor.hero.as_ref().is_some_and(|h| h.res == 1024 && h.body_res == 0)
                && !actor.sha256.contains_key(scalp::FILE)
        }),
        "expected 1K compact heads without body maps or measured scalps"
    );
    Ok(cast)
}

/// Each numbered directory contains the original actor/ and fit/ folders.
/// Load into an owned library so failed validation cannot publish a partial cast.
pub(super) fn install(mut lib: Library, root: &Path, manifest: &[u8]) -> Result<Library> {
    let source = roster(manifest)?;
    let measured = source.residents.len();
    let compact = source.compact_sha256.as_deref().map(|expected| {
        let dir = root.join("compact");
        let bytes = read_limited(&dir.join("cast.json"), 256 << 10)?;
        let cast = compact(&bytes, expected)?;
        Ok::<_, anyhow::Error>((dir, bytes, cast))
    }).transpose()?;
    let count = measured + if compact.is_some() { 32 } else { 0 };
    // Vertex tags have a 16-bit material index. Each target supplies nine
    // roles once, regardless of the number of clothing combinations.
    let targets = measured + if compact.is_some() { 8 } else { 0 };
    ensure!(
        lib.materials.len() <= usize::from(u16::MAX) + 1 - targets * 9,
        "insufficient resident material slots"
    );
    ensure!(
        lib.meshes.len() <= super::super::MAX_MESHES.saturating_sub(count * crate::LODS),
        "insufficient agent mesh slots for {count} actors"
    );
    let first_model = lib.models.len();
    ensure!(lib.meta.model_names.len() == first_model, "inconsistent model names");
    let mut all = Installed::new(manifest, lib.meta.people_models.len(), false);
    let group = *lib
        .meta
        .motion
        .person_group
        .first()
        .context("no generator motion group")?;
    let mut donor = None;
    let mut layers = None;
    for (slot, person) in source.residents.into_iter().enumerate() {
        let dir = root.join((slot + 1).to_string());
        let actor = dir.join("actor");
        let fit = dir.join("fit");
        // Check provenance before the expensive mesh cook. The hashes are
        // compared again to the bytes actually consumed by the importer.
        ensure!(
            hex_digest(&read_limited(&actor.join("cast.json"), 256 << 10)?) == person.actor_sha256
                && hex_digest(&read_limited(&fit.join("fit.json"), 16 << 10)?) == person.fit_sha256,
            "resident {} does not match its collection",
            slot + 1
        );
        let first_groom = lib.strand_grooms.len();
        lib = lib
            .assemble_profile(&actor, true, Some(&fit), slot)
            .with_context(|| format!("fitting resident {}", slot + 1))?;
        let mut part = lib
            .meta
            .metahuman_actor
            .take()
            .context("missing fitted model")?;
        ensure!(
            part.manifest_sha256 == person.actor_sha256
                && part.fit_sha256.as_deref() == Some(person.fit_sha256.as_str()),
            "resident changed during cook"
        );
        let id = part
            .portrait_model()
            .context("expected a single measured model")?;
        check_layers(&lib, slot, first_groom, &mut layers)?;
        all.knees.append(&mut part.knees);
        let stature = part.stature_m.context("missing fitted height")?;
        let measured = Measurement::take(&mut part, None)?;
        // Each private single-actor cook may label its only look identically.
        // Use its content fingerprint to distinguish it even after reordering.
        let name = &mut lib.meta.model_names[id as usize];
        name.push('-');
        name.push_str(&person.actor_sha256[..12]);
        all.names.push(name.clone());
        if source.expression_source_sha256.as_ref() == Some(&person.actor_sha256) {
            donor = Some(expressions::Donor::new(&actor, &person.actor_sha256)?);
            all.expression_source_sha256 = Some(person.actor_sha256);
        }
        all.models.push(id);
        all.measurements.insert(id, measured);
        all.eye_overlays.append(&mut part.eye_overlays);
        all.face_keys.append(&mut part.face_keys);
        lib.meta.people_models.push(id);
        lib.meta.motion.person_group.push(group);
        lib.meta.family_heights.push(stature);
    }
    if let Some((dir, bytes, cast)) = compact {
        // The normal installer appends layers, atlases and mesh IDs to the
        // measured library. Its registry still uses local compact indices.
        lib = lib.assemble_cast(&dir, false, None, measured, &bytes, cast, donor.as_ref(), None, false, None)
            .context("installing compact crowd")?;
        let mut part = lib.meta.metahuman_actor.take().context("missing compact models")?;
        ensure!(
            source.compact_sha256.as_deref() == Some(part.manifest_sha256.as_str())
                && part.first_pool == all.first_pool + measured
                && lib.hd_heads.len() == measured + 8
                && part.models.len() == 32,
            "inconsistent compact models or layers"
        );
        all.models.append(&mut part.models);
        all.names.append(&mut part.names);
        all.eye_overlays.append(&mut part.eye_overlays);
        all.face_keys.append(&mut part.face_keys);
        all.appearances = part.appearances.take();
        ensure!(
            all.face_keys.len() == measured + 8 && all.face_keys.iter().all(Option::is_some),
            "mixed residents require recorded face identities"
        );
    }
    ensure!(
        all.names.iter().collect::<BTreeSet<_>>().len() == all.models.len(),
        "duplicate resident appearance key"
    );
    let mut names = BTreeSet::new();
    for &id in &all.models {
        let name = &lib.meta.model_names[id as usize];
        ensure!(
            names.insert(name) && !lib.meta.model_names[..first_model].contains(name),
            "duplicate installed model key {name}"
        );
    }
    lib.meta.metahuman_actor = Some(all);
    Ok(lib)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metahuman_mixed_prefix_and_face_groups_are_stable_across_looks() {
        use crate::wardrobe::Generator;
        use serde_json::json;
        let mut installed = Installed::new(b"fixture", 3, false);
        let bind = crate::npc_live_motion::canonical_bip_bind();
        for model in [5, 6] {
            let rest = ActorRest::from_authored_metres(bind, bind).unwrap();
            installed.measurements.insert(model, Measurement {
                rest: Box::new(rest), sources: Vec::new(), crown: 1.8, portrait: None,
            });
        }
        let collection: collection::Collection = serde_json::from_value(json!({
            "version": 1, "looks_per_target": 4,
            "targets": [
                {"head":"a", "body":"A", "grooms":["a0","a1"], "garments":["x","y"], "footwear":"shoe"},
                {"head":"b", "body":"B", "grooms":["b0","b1"], "garments":["x","y"], "footwear":"shoe"}
            ]
        })).unwrap();
        installed.appearances = Some(collection.register().unwrap());
        installed.models = (5..15).collect();
        // Two cooks of the same identity, followed by a different seed.
        let key = |seed, id| FaceKey::from_provenance(&json!({
            "inputs": {"identity": {"generator_sha256": "f".repeat(64), "seed": seed, "identity": id}}
        }));
        installed.face_keys = vec![key(42, 1), key(42, 2), key(42, 2), key(43, 2)];
        assert_eq!(installed.target_count(), 4);
        let groups: Vec<_> = (0..10).map(|s| installed.identity_group(s).unwrap()).collect();
        assert_eq!(groups, [0, 1, 1, 3, 1, 3, 1, 3, 1, 3]);
        assert_eq!(installed.target_index(10), None);
        assert_eq!(installed.identity_group(10), None);
        let generator = Generator::new(42);
        let mut used = BTreeSet::new();
        for id in 0..1024 {
            let outfit = generator.citizen(0, id);
            let slot = installed.generated_pool(generator, outfit);
            let family = generator.model(outfit, 7);
            assert_eq!(slot, installed.generated_pool(generator, outfit & 0x00ff_ffff));
            used.insert(slot);
            if let Some(relative) = slot.checked_sub(installed.first_pool) {
                assert_eq!(installed.target_index(relative), Some(family - installed.first_pool));
            } else {
                assert_eq!(slot, family);
            }
        }
        assert_eq!(used.len(), 13);
    }

    #[test]
    fn metahuman_mixed_roster_pins_the_exact_complete_compact_pack() {
        use serde_json::json;
        let digest = "a".repeat(64);
        let mut data = json!({
            "version": 1,
            "residents": [{"actor_sha256": digest, "fit_sha256": digest}],
        });
        let parse = |value: &serde_json::Value| roster(&serde_json::to_vec(value).unwrap());
        assert!(parse(&data).unwrap().compact_sha256.is_none());
        data["compact_sha256"] = json!("bad");
        assert!(parse(&data).is_err());
        data["compact_sha256"] = json!("../compact");
        assert!(parse(&data).is_err());
        data["compact_sha256"] = json!("a".repeat(64));
        assert!(parse(&data).is_ok());
        data["compact_path"] = json!("../other");
        assert!(parse(&data).is_err());

        let mut cast = json!({
            "version": 1, "pivots": [],
            "actors": [],
            "collection": {"version": 1, "looks_per_target": 4, "targets": []},
        });
        for i in 0..8 {
            let key = i.to_string();
            let parts = collection::PARTS.into_iter()
                .map(|name| (name, digest.clone())).collect::<BTreeMap<_, _>>();
            cast["actors"].as_array_mut().unwrap().push(json!({
                "name": key, "male": false, "source": "fixture", "license": "fixture",
                "sha256": parts,
                "hero": {"male": false, "head_center": [0., 1.6, 0., 0.2],
                    "eyes": [[0., 1.6, 0., 0.01], [0., 1.6, 0., 0.01]], "iris": 0,
                    "hair_rgb": [0., 0., 0.], "melanin": 0, "res": 1024, "body_res": 0},
            }));
            cast["collection"]["targets"].as_array_mut().unwrap().push(json!({
                "head": key, "body": key, "grooms": ["a", "b"],
                "garments": ["c", "d"], "footwear": "e"
            }));
        }
        let validate = |value: &serde_json::Value| {
            let bytes = serde_json::to_vec(value).unwrap();
            compact(&bytes, &hex_digest(&bytes))
        };
        assert!(validate(&cast).is_ok());
        let mut altered = serde_json::to_vec(&cast).unwrap();
        let expected = hex_digest(&altered);
        altered.push(b' ');
        assert!(compact(&altered, &expected).is_err());
        let mut bad = cast.clone();
        bad["actors"][3]["hero"]["res"] = json!(2048);
        assert!(validate(&bad).is_err());
        let mut bad = cast.clone();
        bad["actors"][3]["hero"]["body_res"] = json!(1024);
        assert!(validate(&bad).is_err());
        cast["collection"]["looks_per_target"] = json!(2);
        assert!(validate(&cast).is_err());
    }

    #[test]
    fn metahuman_mixed_requires_a_known_expression_source_and_receiver() {
        let stamp = "1".repeat(64);
        let mut index = serde_json::json!({
            "version": 1, "residents": [{"actor_sha256":stamp, "fit_sha256":"2".repeat(64)}],
            "expression_source_sha256":stamp,
        });
        assert!(roster(&serde_json::to_vec(&index).unwrap()).is_err());
        index["compact_sha256"] = "3".repeat(64).into();
        assert!(roster(&serde_json::to_vec(&index).unwrap()).is_ok());
        index["expression_source_sha256"] = "4".repeat(64).into();
        assert!(roster(&serde_json::to_vec(&index).unwrap()).is_err());
    }

    #[test]
    fn measured_roster_refuses_duplicates_paths_and_unbound_fits() {
        let actor = "c".repeat(64);
        let record = serde_json::json!({"actor_sha256":actor, "fit_sha256":"a".repeat(64)});
        let attempt = |rows| {
            roster(&serde_json::to_vec(&serde_json::json!({"version":1,"residents":rows})).unwrap())
        };
        assert!(attempt(vec![record.clone()]).is_ok());
        assert!(attempt(vec![]).is_err());
        assert!(attempt(vec![record.clone(), record.clone()]).is_err());
        let mut bad = record.clone();
        bad["path"] = serde_json::json!("../other");
        assert!(attempt(vec![bad]).is_err());
        let mut bad = record;
        bad["fit_sha256"] = serde_json::json!("bad");
        assert!(attempt(vec![bad]).is_err());
    }
}
