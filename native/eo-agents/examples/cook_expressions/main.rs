// SPDX-License-Identifier: Apache-2.0
//! Bake the source rig into a separate private actor and corresponding fit.
//! Usage: cook_expressions FACE.dna ACTOR FIT NEW_DIRECTORY [EDIT.json]
mod blink;
mod dye;
mod exposure;
mod feather;
#[path = "../face_input/mod.rs"]
mod face_input;
mod iris;
mod lip_transfer;
mod mapping;
mod mouth;
mod pack;
mod pairs;
mod physique;
mod pigment;
mod points;
mod ribbons;
mod scalp;
mod surface;
mod variant;

use anyhow::{Context, Result, ensure};
use eo_agents::{
    dna::{Model, Surface},
    library::metahuman::expressions::{ACTIONS, Samples},
    morphs::*,
};
use glam::Vec3;
use mapping::Head;
use std::path::PathBuf;

fn control_names(key: usize) -> &'static [&'static str] {
    match key {
        AK_JAW_LEFT => &["jawLeft"],
        AK_JAW_RIGHT => &["jawRight"],
        AK_JAW_FORWARD => &["jawFwd"],
        AK_TONGUE_OUT => &["tongueOut"],
        AK_MOUTH_FUNNEL => &[
            "mouthFunnelUL",
            "mouthFunnelUR",
            "mouthFunnelDL",
            "mouthFunnelDR",
        ],
        AK_MOUTH_PUCKER => &[
            "mouthLipsPurseUL",
            "mouthLipsPurseUR",
            "mouthLipsPurseDL",
            "mouthLipsPurseDR",
        ],
        AK_MOUTH_STRETCH_L => &["mouthStretchL"],
        AK_MOUTH_STRETCH_R => &["mouthStretchR"],
        AK_MOUTH_FROWN_L => &["mouthCornerDepressL"],
        AK_MOUTH_FROWN_R => &["mouthCornerDepressR"],
        AK_MOUTH_PRESS_L => &["mouthPressUL", "mouthPressDL"],
        AK_MOUTH_PRESS_R => &["mouthPressUR", "mouthPressDR"],
        AK_MOUTH_ROLL_LOWER => &["mouthLowerLipRollInL", "mouthLowerLipRollInR"],
        AK_MOUTH_ROLL_UPPER => &["mouthUpperLipRollInL", "mouthUpperLipRollInR"],
        AK_MOUTH_SHRUG_LOWER => &["jawChinRaiseDL", "jawChinRaiseDR"],
        AK_MOUTH_SHRUG_UPPER => &["jawChinRaiseUL", "jawChinRaiseUR"],
        AK_MOUTH_LEFT => &["mouthLeft"],
        AK_MOUTH_RIGHT => &["mouthRight"],
        AK_BROW_DOWN_L => &["browDownL"],
        AK_BROW_DOWN_R => &["browDownR"],
        AK_BROW_INNER_UP => &["browRaiseInL", "browRaiseInR"],
        AK_CHEEK_PUFF => &["mouthCheekBlowL", "mouthCheekBlowR"],
        AK_EYE_WIDE_L => &["eyeWidenL"],
        AK_EYE_WIDE_R => &["eyeWidenR"],
        AK_NOSE_SNEER_L => &["noseWrinkleL"],
        AK_NOSE_SNEER_R => &["noseWrinkleR"],
        _ => &[],
    }
}

// A full press on the archetype can drive both inner lips through
// the narrower fitted incisors. Sample within the measured contact
// range and use the same scale for single poses and pair residuals.
fn sample_strength(key: usize) -> f32 {
    match key {
        AK_MOUTH_PRESS_L | AK_MOUTH_PRESS_R => 0.15,
        _ => 1.,
    }
}

fn sample(model: &Model, head: &Head) -> Result<Vec<Vec<(u32, Vec3)>>> {
    let rig = model.rig();
    let mut skin = model.skin();
    let neutral = rig.neutral();
    let surfaces = || {
        model
            .meshes()
            .iter()
            .map(|_| Surface::default())
            .collect::<Vec<_>>()
    };
    let mut rest = surfaces();
    let mut posed = surfaces();
    skin.pose(&neutral)?;
    for (i, s) in rest.iter_mut().enumerate() {
        skin.deform(i, s)?;
    }
    let mut result = Vec::new();
    for &key in ACTIONS {
        ensure!(
            !head.actions.contains(&key),
            "native key {key} already has authored samples"
        );
        let mut controls = neutral.clone();
        let names = control_names(key);
        ensure!(!names.is_empty(), "unmapped expression key {key}");
        for name in names {
            let id = format!("CTRL_expressions.{name}");
            let slot = rig
                .definition()
                .raw
                .iter()
                .position(|c| c == &id)
                .with_context(|| format!("missing {id}"))?;
            controls[slot] = sample_strength(key);
        }
        skin.pose(&controls)?;
        for (i, s) in posed.iter_mut().enumerate() {
            skin.deform(i, s)?;
        }
        let dp = head.transfer(model, &rest, &posed)?;
        let mut entries = Vec::new();
        let mut max = [0f32; 5];
        for (i, (&offset, role)) in dp.iter().zip(&head.roles).enumerate() {
            let k = match role[3] {
                0x11 => 0,
                0x58 => 1,
                0x87 => 2,
                0x75 => 3,
                _ => 4,
            };
            let mm = 1000. * offset.length();
            max[k] = max[k].max(mm);
            if mm >= 0.004 {
                entries.push((i as u32, offset));
            }
        }
        eprintln!(
            "key {key:2} {:5} max mm skin/teeth/ribbon/wet/eye {max:.3?} {}",
            entries.len(),
            names.join("+")
        );
        ensure!(!entries.is_empty(), "no response to {names:?}");
        result.push(entries);
    }
    Ok(result)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if args.len() == 5 && args[0] == std::path::Path::new("--iris") {
        let recipe = &args[4];
        let request = serde_json::from_slice(&pack::read(recipe, 128 << 10)?)?;
        let mut original = pack::Original::open_material(&args[1], &args[2])?;
        iris::apply(recipe.parent().context("iris recipe directory")?, &request, &mut original)?;
        return original.export_material(&args[3]);
    }
    ensure!(
        (4..=5).contains(&args.len())
            || (args.len() == 6 && args[4] == std::path::Path::new("--body-dna")),
        "usage: cook_expressions FACE.dna ACTOR FIT NEW_DIRECTORY [EDIT.json | --body-dna Body.dna]\n       cook_expressions --iris ACTOR FIT NEW_DIRECTORY IRIS.json"
    );
    let (source, actor, fit, out) = (&args[0], &args[1], &args[2], &args[3]);
    ensure!(!out.try_exists()?, "output directory already exists");
    let dna = pack::read(source, 256 << 20)?;
    let model = Model::read(&dna, 0)?;
    let mut original = pack::Original::open(actor, fit, &dna)?;
    if let Some(body) = args.get(5) {
        let bind = original.body_bind()?;
        original.author_knees(&pack::read(body, 128 << 20)?, &bind, None)?;
    } else if let Some(edit) = args.get(4) {
        variant::apply(edit, &mut original, &model)?;
    }
    let head = Head::read(&original.head, &model)?;
    if original.registered_head()? && head.actions.contains(&mouth::PAIR) {
        let profile = exposure::sample(&mut original.head, &head, &model)?;
        let mut report = mouth::repair(&mut original.head, &head, &model)?
            .unwrap_or_else(|| serde_json::json!({"triangle_samples_before": 0}));
        report["source_lip_motion"] = profile;
        original.record_smile(report)?;
    }
    let actions = sample(&model, &head)?;
    let pairs = pairs::sample(&model, &head)?;
    let bytes = Samples::encode_with_pairs(
        &original.source,
        &original.target,
        head.points.len(),
        &actions,
        &pairs,
    )?;
    let check = Samples::decode(
        &bytes,
        &original.source,
        &original.target,
        head.points.len(),
    )?;
    check.validate_head(&head.roles)?;
    let mut count = 0usize;
    let mut peak = 0f32;
    for (key, sampled) in ACTIONS
        .iter()
        .copied()
        .zip(&actions)
        .chain(pairs.iter().map(|(key, row)| (*key as usize, row)))
    {
        let decoded = check.get(key).context("missing action after encoding")?;
        ensure!(decoded.len() == sampled.len(), "lost samples");
        count += sampled.len();
        for (&(i, p), &(j, q)) in decoded.iter().zip(sampled) {
            ensure!(i == j, "reordered samples");
            peak = peak.max(p.distance(q) * 1000.);
        }
    }
    ensure!(peak < 0.0018, "quantization displacement {peak} mm");
    println!(
        "actions={} speech_pairs={} samples={count} bytes={} max_stored_error_mm={peak:.7} sha256={}",
        ACTIONS.len(),
        pairs.len(),
        bytes.len(),
        pack::sha(&bytes)
    );
    original.export(out, &bytes)
}
