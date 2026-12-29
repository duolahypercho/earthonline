// SPDX-License-Identifier: Apache-2.0
//! A scoped, startup-only assignment of verified portraits to daily residents.
//! Source slots are one-based and never depend on camera or draw order.
use crate::{house_settings, quality::NpcLifeOptions};
use anyhow::{Context, Result, ensure};
use eo_agents::{humans::BodyStyle, library::Library, wardrobe::Generator};
use eo_assets::material_record::Value;
use eo_sim::life::{AgeGroup, RESIDENT_VEHICLE_ID_BASE, RESIDENT_WALKER_ID_BASE};
use std::io::Read;
use std::path::Path;

const SETTING: &str = "npc/planning.resident_cast";
// These are the immutable grp24b handoff records. The native importer still
// verifies the complete collection, including inactive components and licenses.
const CAST: &str = "4a0bb489a2e5991f20066a0b5304c58e9c9b895837804e0433b7eef6591f2e16";
const INDEX: &str = "9eb3bd9f6e0191080e0a903ecb431230d732f3a1c464d5e94c900eaa47d025ec";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Selection {
    pairs: Vec<(u32, usize)>,
    roster: Vec<u32>,
    world: u32,
}

fn parse(values: &[f64], roster: Vec<u32>, world: u32) -> Result<Selection> {
    ensure!(matches!(values.len(), 2 | 4 | 6),
        "{SETTING} needs one to three resident and source-slot pairs");
    let mut pairs = Vec::new();
    for pair in values.chunks_exact(2) {
        let (id, slot) = (pair[0], pair[1]);
        ensure!((0. ..f64::from(RESIDENT_VEHICLE_ID_BASE - RESIDENT_WALKER_ID_BASE)).contains(&id)
            && id.fract() == 0. && [1., 3., 5.].contains(&slot),
            "{SETTING} needs a whole resident ID and an authored slot (1, 3 or 5)");
        let (id, slot) = (id as u32, slot as usize);
        ensure!(roster.contains(&id), "resident {id} is outside the daily roster");
        ensure!(!pairs.iter().any(|&(other, source)| other == id || source == slot),
            "{SETTING} repeats a resident or source slot");
        pairs.push((id, slot));
    }
    // The single-actor loader exposes only the authored lob; the group
    // importer needs at least two slots and supplies the other two cuts.
    ensure!(pairs.len() != 1 || pairs[0].1 == 1, "a single resident requires slot 1 (lob)");
    pairs.sort_unstable();
    Ok(Selection { pairs, roster, world })
}

fn scoped() -> Result<Option<Selection>> {
    let value = house_settings::read(|s| {
        if s.setting(SETTING).is_none() {
            return Ok(Value::Own);
        }
        let here = crate::scoped_settings::in_city(s);
        s.resolve(SETTING, &here, &Value::Own).map(|v| v.value)
    }).transpose()?.unwrap_or(Value::Own);
    match value {
        Value::Own => Ok(None),
        Value::Vector(values) => {
            let (roster, _, world) = super::planning::day_profile()?;
            parse(&values, roster, world).map(Some)
        }
        _ => anyhow::bail!("{SETTING} must be a list of resident and source-slot pairs"),
    }
}

fn check_flags(npc: &NpcLifeOptions) -> Result<()> {
    ensure!(npc.daily && npc.routines && npc.behavior && npc.llm_mind
        && npc.live_pose && npc.hd_head && npc.morphs && npc.eyes
        && npc.human_generator.is_some() && npc.human_body == BodyStyle::Fitted,
        "{SETTING} requires --npc-daily, --npc-life, --npc-llm-mind, --npc-hero, --human-generator and --human-body");
    Ok(())
}

/// Capture the request once in the library recipe, including for a recook.
pub(super) fn selection(
    npc: &NpcLifeOptions, actor: bool, fit: bool, crowd: bool,
) -> Result<Option<Selection>> {
    let request = scoped()?;
    if request.is_some() {
        ensure!(actor && fit && !crowd,
            "{SETTING} needs --metahuman-actor <grp24b>/actor and --metahuman-fit <grp24b>/fit without a crowd");
        check_flags(npc)?;
    }
    Ok(request)
}

/// Call after enrollment, before enabling presentation for this simulation.
pub(super) fn validate_actors(life: &eo_sim::LifeSim, selection: &Selection) -> Result<()> {
    ensure!(scoped()?.as_ref() == Some(selection), "resident cast or daily roster changed; restart");
    life.check_daily_roster(&selection.roster)?;
    for &(id, _) in &selection.pairs {
        let actor = life.citizens.iter().find(|c| c.id == id)
            .with_context(|| format!("missing resident {id}"))?;
        ensure!(life.daily_resident(id) && actor.profile.age_group == AgeGroup::Adult
            && actor.walker_id == RESIDENT_WALKER_ID_BASE + id,
            "resident {id} is not an enrolled adult with its original walker");
    }
    Ok(())
}

fn verify_manifest(path: &Path, limit: u64, expected: &str, version: u64) -> Result<()> {
    let file = std::fs::File::open(path).with_context(|| format!("missing {}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= limit, "oversized manifest {}", path.display());
    let manifest: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("invalid {}", path.display()))?;
    ensure!(manifest["version"].as_u64() == Some(version)
        && eo_assets::glb::sha256_hex(&bytes) == expected,
        "expected the approved grp24b version {version} manifest at {}", path.display());
    Ok(())
}

/// The legacy path is untouched. A named cast is published only after its
/// complete import and explicit, region-zero binding have both succeeded.
pub(super) fn install(
    lib: Library, root: &Path, profile: &Path, npc: &NpcLifeOptions, selection: Option<&Selection>,
) -> Result<Library> {
    let Some(selection) = selection else {
        return lib.with_metahuman_fit(root, profile)
            .context("expected an individual actor and fit; grp24b needs an explicit npc/planning.resident_cast");
    };
    check_flags(npc)?;
    ensure!(lib.generator == npc.human_generator.map(Generator::new), "unexpected wardrobe seed");
    verify_manifest(&root.join("cast.json"), 256 << 10, CAST, 2)?;
    verify_manifest(&profile.join("fit.json"), 16 << 10, INDEX, 3)?;
    let slots = selection.pairs.iter().map(|&(_, slot)| slot).collect::<Vec<_>>();
    let pool = lib.meta.people_models.clone();
    let heights = lib.meta.family_heights.clone();
    let player = lib.meta.player_model;
    let single = slots.len() == 1;
    let lib = if single {
        lib.with_lob_actor(root, profile, slots[0])
    } else {
        lib.with_styled_fitted_group(root, profile, &slots)
    }.context("unable to import the complete measured resident cast")?;
    let cast = lib.meta.metahuman_actor.as_ref().context("missing measured cast")?;
    let measured = if single { 0 } else { slots.len() };
    ensure!(cast.manifest_sha256 == CAST && cast.models.len() == slots.len()
        && cast.measured_portraits().count() == measured
        && lib.meta.people_models == pool && lib.meta.family_heights == heights
        && lib.meta.player_model == player, "resident cast changed the ordinary library");
    let generator = lib.generator.context("missing resident wardrobe")?;
    let mut bindings = Vec::new();
    for &(id, slot) in &selection.pairs {
        let model = if single {
            let portrait = cast.selected_portrait.as_ref().context("missing single portrait")?;
            ensure!(portrait.index_sha256 == INDEX && portrait.slot == slot
                && portrait.requested_hair == "lob", "unexpected single portrait or cut");
            cast.portrait_model().context("missing fitted lob")?
        } else {
            let portrait = cast.measured_portrait(slot).context("missing selected portrait")?;
            ensure!(portrait.index_sha256 == INDEX && portrait.applied_hair == portrait.requested_hair,
                "unexpected measured fit or cut for slot {slot}");
            portrait.model
        };
        let hero = lib.meta.hero_models.iter().find(|h| h.model == model)
            .context("missing measured hero")?;
        let family = generator.model(generator.citizen(0, id), pool.len());
        ensure!(!pool.contains(&model) && lib.meta.person_female(family) == Some(!hero.is_male),
            "resident {id} does not match the measured body or cut for slot {slot}");
        bindings.push((id, model));
    }
    let lib = lib.bind_resident_portraits(&selection.pairs)?;
    for (id, model) in bindings {
        ensure!(lib.resident_portrait_model(0, id) == Some(model)
            && lib.resident_portrait_model(1, id).is_none(),
            "resident {id} has no isolated portrait binding");
    }
    Ok(lib)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_slots_are_explicit_and_order_independent() {
        let parse_pair = |values: &[f64]| parse(values, vec![8, 547, 118], 0);
        let a = parse_pair(&[8., 1., 547., 3.]).unwrap();
        let b = parse_pair(&[547., 3., 8., 1.]).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.pairs, [(8, 1), (547, 3)]);
        assert_eq!(parse_pair(&[8., 1.]).unwrap().pairs, [(8, 1)]);
        for bad in [
            &[8., 3.][..], &[8., 1., 547.], &[8., 1., 8., 3.], &[8., 1., 547., 1.],
            &[8., 1., 547., 2.], &[8., 1., 547., 3.5], &[8., 1., 77., 3.],
            &[8., 1., f64::NAN, 3.], &[8., 1., 547., 3., 118., 5., 0., 7.],
        ] {
            assert!(parse_pair(bad).is_err());
        }
    }

    #[test]
    fn missing_or_unsupported_manifest_has_an_actionable_error() {
        let missing = Path::new("missing-resident-portrait").join("cast.json");
        let err = verify_manifest(&missing, 256 << 10, CAST, 2).unwrap_err();
        assert!(err.to_string().contains("cast.json"));
        assert!(check_flags(&NpcLifeOptions::OFF).is_err());
    }

    #[test]
    fn default_fit_needs_no_resident_flags_and_named_cast_is_explicit() -> Result<()> {
        house_settings::test_edit("{}");
        assert!(selection(&NpcLifeOptions::OFF, true, true, false)?.is_none());
        house_settings::test_edit(r#"{"world":{"npc/planning.resident_ids":[8,547],
            "npc/planning.resident_cast":[547,3,8,1]}}"#);
        let npc = NpcLifeOptions {
            daily: true, routines: true, behavior: true, llm_mind: true,
            live_pose: true, hd_head: true, morphs: true, eyes: true,
            human_generator: Some(23), human_body: BodyStyle::Fitted, ..NpcLifeOptions::OFF
        };
        assert!(selection(&npc, true, false, false).is_err());
        assert!(selection(&npc, true, true, true).is_err());
        let selected = selection(&npc, true, true, false)?.context("missing selection")?;
        assert_eq!(selected.pairs, [(8, 1), (547, 3)]);
        house_settings::test_edit("{}");
        Ok(())
    }

    #[test]
    #[ignore = "requires the authorized EO_GRP24B pair and EO_REPO_ROOT motion packs"]
    fn installed_group_binds_only_the_requested_residents() -> Result<()> {
        let root = std::env::var_os("EO_GRP24B").context("set EO_GRP24B to the approved group directory")?;
        let repo = std::env::var_os("EO_REPO_ROOT").context("set EO_REPO_ROOT to the native asset root")?;
        let selection = parse(&[547., 3., 8., 1.], vec![8, 118, 547], 0)?;
        let npc = NpcLifeOptions {
            daily: true, routines: true, behavior: true, llm_mind: true,
            live_pose: true, hd_head: true, morphs: true, eyes: true,
            human_generator: Some(42), human_body: BodyStyle::Fitted, ..NpcLifeOptions::OFF
        };
        let lib = Library::cook_generated_sample(Path::new(&repo))?;
        let pool = lib.meta.people_models.clone();
        let actor = Path::new(&root).join("actor");
        let profile = Path::new(&root).join("fit");
        let lib = install(lib, &actor, &profile, &npc, Some(&selection))?;
        let cast = lib.meta.metahuman_actor.as_ref().context("missing cast")?;
        for &(id, slot) in &selection.pairs {
            let portrait = cast.measured_portrait(slot).context("missing portrait")?;
            assert_eq!(lib.resident_portrait_model(0, id), Some(portrait.model));
            assert_eq!(lib.resident_portrait_model(1, id), None);
            assert_eq!(portrait.applied_hair, if slot == 1 { "lob" } else { "ponytail" });
        }
        assert_eq!(lib.resident_portrait_model(0, 118), None);
        assert_eq!(lib.meta.people_models, pool);
        drop(lib);
        let selection = parse(&[8., 1.], vec![8, 118, 547], 0)?;
        let lib = Library::cook_generated_sample(Path::new(&repo))?;
        let lib = install(lib, &actor, &profile, &npc, Some(&selection))?;
        let cast = lib.meta.metahuman_actor.as_ref().context("missing single cast")?;
        assert_eq!(lib.resident_portrait_model(0, 8), cast.portrait_model());
        assert!(lib.resident_portrait_model(0, 547).is_none());
        assert!(lib.resident_portrait_model(0, 118).is_none());
        assert_eq!(lib.meta.people_models, pool);
        Ok(())
    }
}
