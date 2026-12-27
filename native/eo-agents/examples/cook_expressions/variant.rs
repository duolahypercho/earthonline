// SPDX-License-Identifier: Apache-2.0
//! Local rest editing. Acquire the face and body on their original source
//! frames, apply the requested changes, then reunite them at the neck seam.
use crate::{
    blink, dye, face_input,
    mapping::Head,
    pack::{self, Original, read, sha},
    physique, pigment, points, scalp, surface,
};
use anyhow::{Context, Result, ensure};
use eo_agents::dna::{
    Model,
    body::BodyModel,
    identity::{self, FaceFit, FaceSpace},
};
use glam::Vec3;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ColorSource {
    crowd: PathBuf,
    resident: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    name: String,
    plugin_root: PathBuf,
    source_state: PathBuf,
    source_mesh: PathBuf,
    donor_state: Option<PathBuf>,
    #[serde(default)]
    study: Option<String>,
    #[serde(default)]
    regions: BTreeMap<String, f32>,
    #[serde(default)]
    region_offsets_mm: BTreeMap<String, [f32; 3]>,
    #[serde(default)]
    offsets_mm: BTreeMap<String, [f32; 3]>,
    #[serde(default)]
    brow_offsets_mm: BTreeMap<String, [f32; 3]>,
    body_dna: Option<PathBuf>,
    physique: Option<String>,
    mass_kg: Option<physique::MassKg>,
    toe_allowance_mm: Option<f32>,
    complexion: Option<ColorSource>,
    local_skin: Option<Value>,
    lip_contrast: Option<crate::lip_transfer::Request>,
    #[serde(default)]
    skin_detail: bool,
    hair_color: Option<ColorSource>,
    dye: Option<dye::Palette>,
    iris: Option<crate::iris::Request>,
    #[serde(default)]
    measurements: BTreeMap<String, f64>,
}

fn checked_brow(name: &str, [x, y, z]: [f32; 3]) -> bool {
    matches!(
        name,
        "landmark_8" | "landmark_9" | "landmark_10" | "landmark_31" | "landmark_32" | "landmark_33"
    ) && x == 0.
        && z == 0.
        && y.abs() <= 2.
}

#[cfg(test)]
#[test]
fn brow_refinement_only_moves_measured_brow_points_vertically() {
    for name in ["landmark_8", "landmark_9", "landmark_10", "landmark_31", "landmark_32", "landmark_33"] {
        for y in [-2., 0., 2.] {
            assert!(checked_brow(name, [0., y, 0.]));
        }
        for v in [[0., 2.01, 0.], [0.1, 0., 0.], [0., 0., -0.1], [0., f32::NAN, 0.]] {
            assert!(!checked_brow(name, v));
        }
    }
    assert!(!checked_brow("landmark_08", [0., 1., 0.]));
    assert!(!checked_brow("landmark_7", [0., 1., 0.]));
}

fn registered(path: &Path, source: &Value) -> Result<Vec<u8>> {
    let bytes = read(path, 128 << 20)?;
    ensure!(
        source == &sha(&bytes),
        "unregistered source file {}",
        path.display()
    );
    Ok(bytes)
}

fn center(fit: &FaceFit, model: &Model, name: &str) -> Result<Vec3> {
    let i = model
        .rig()
        .definition()
        .joints
        .iter()
        .position(|s| s == name)
        .with_context(|| format!("missing joint {name}"))?;
    Ok(fit.joints[i] * 0.01)
}

fn shift_pivots(
    bind: &mut [Vec3; 55],
    model: &Model,
    previous: &FaceFit,
    next: &FaceFit,
) -> Result<()> {
    // The eyes use measured sphere centres. The jaw has a custom pivot, so
    // retain its local offset from the calibrated joint.
    for (slot, name) in [(7, "FACIAL_L_Eye"), (8, "FACIAL_R_Eye")] {
        let source = center(previous, model, name)?;
        ensure!(
            bind[slot].distance(source) < 0.0001,
            "wrong anchor eye for {name}"
        );
        bind[slot] = center(next, model, name)?;
    }
    bind[6] += center(next, model, "FACIAL_C_Jaw")? - center(previous, model, "FACIAL_C_Jaw")?;
    Ok(())
}

impl Edit {
    fn local(&mut self, base: &Path) {
        for path in [
            &mut self.plugin_root,
            &mut self.source_state,
            &mut self.source_mesh,
        ]
        .into_iter()
        .chain(self.body_dna.iter_mut())
        .chain(self.donor_state.iter_mut())
        .chain(
            self.complexion
                .iter_mut()
                .chain(self.hair_color.iter_mut())
                .map(|c| &mut c.crowd),
        ) {
            *path = base.join(&*path);
        }
    }

    fn tint(
        &self,
        original: &mut Original,
        local: Option<&crate::feather::LocalSkin>,
    ) -> Result<Value> {
        let Some(c) = self.complexion.as_ref() else {
            return Ok(Value::Null);
        };
        ensure!(
            original.cast["actors"][0]["hero"]["melanin"] == 182,
            "inconsistent source melanin"
        );
        for name in ["head.bc3", "body.bc3", "crowd.rgba"] {
            if !original.updated.contains_key(name) {
                let bytes = original.part(name)?;
                original.updated.insert(name.into(), bytes);
            }
        }
        let report = pigment::apply(&c.crowd, c.resident, &mut original.updated, local)?;
        let terms = &original.proof["inputs"]["face"]["license_sha256"];
        for record in ["baseline_source", "resident_source"] {
            ensure!(
                &report[record]["license_sha256"] == terms,
                "missing shared complexion license"
            );
        }
        original.cast["actors"][0]["hero"]["melanin"] = report["melanin"].clone();
        Ok(report)
    }

    fn resize(&mut self, original: &mut Original, bind: &mut [Vec3; 55]) -> Result<(Vec3, Option<physique::MassReport>)> {
        if self.measurements.is_empty() && self.physique.is_none()
            && self.mass_kg.is_none() && self.toe_allowance_mm.is_none()
        {
            if let Some(path) = &self.body_dna {
                let data = registered(
                    path,
                    &original.proof["inputs"]["authored_rest"]["creator"]["Body.dna"],
                )?;
                original.author_knees(&data, bind, None)?;
            }
            return Ok((Vec3::ZERO, None));
        }
        if self.toe_allowance_mm.is_some() {
            ensure!(
                original.proof["inputs"]["portrait"]["shoes"] == "Earth geometry, UE DefaultGarment fabric patches"
                    && original.proof["inputs"]["authored_rest"]["native_fit"]["footwear"].is_null(),
                "expected the original fitted footwear"
            );
        }
        let input = self
            .body_dna
            .as_ref()
            .context("need the source body DNA for physique, relative mass or footwear")?;
        let path = self
            .plugin_root
            .join("MetaHumanCharacter/Content/Body/IdentityTemplate/body_model.dna");
        let template = BodyModel::read(&read(&path, 96 << 20)?)?;
        let data = registered(
            input,
            &original.proof["inputs"]["authored_rest"]["creator"]["Body.dna"],
        )?;
        let model = Model::read(&data, 0)?;
        if let Some(build) = &self.physique {
            let k = ["lean", "strong", "full"]
                .iter()
                .position(|&q| q == build)
                .context("unknown physique profile")?;
            for &(name, value) in &physique::suggestions(&template, &model)?[k] {
                self.measurements.entry(name.into()).or_insert(value);
            }
        }
        for name in [
            "body.eom",
            "outfit.eom",
            "outfit_alt.eom",
            "shoes.eom",
            "head.eom",
        ] {
            let source = original.part(name)?;
            original.updated.insert(name.into(), source);
        }
        let (shift, centres, mass_report) =
            physique::reshape(
                &template,
                &model,
                &self.measurements,
                self.mass_kg,
                self.toe_allowance_mm,
                &mut original.updated,
                bind,
            )?;
        original.author_knees(&data, bind, Some(&centres))?;
        original.updated.remove("head.eom");
        if let Some(mass) = &mass_report {
            self.measurements.insert("Body Volume".into(), mass.target_volume_litres);
        }
        Ok((shift, mass_report))
    }
}

pub fn apply(file: &Path, original: &mut Original, model: &Model) -> Result<()> {
    let mut edit: Edit = serde_json::from_slice(&read(file, 128 << 10)?)?;
    ensure!(
        !edit.name.trim().is_empty()
            && edit.name.len() <= 48
            && edit
                .name
                .chars()
                .all(|c| c.is_alphanumeric() || "-_ ".contains(c)),
        "invalid study name"
    );
    edit.local(file.parent().context("recipe root")?);
    let mut bind_bytes = original.bind()?;
    let mut bind: [Vec3; 55] = std::array::from_fn(|i| surface::xyz(&bind_bytes[i * 12..]));
    ensure!(bind.iter().all(|p| p.is_finite()), "bad source pivots");
    let old_bind = bind;
    let base = edit
        .plugin_root
        .join("MetaHumanCharacter/Content/Face/IdentityTemplate");
    let landmarks = read(&base.join("face_landmarks.json"), 4 << 20)?;
    let masks = read(&base.join("masks_face.json"), 32 << 20)?;
    let space = FaceSpace::read(
        model,
        &read(
            &base.join("rig_calibration_models/geo_and_bindpose.pca"),
            256 << 20,
        )?,
        &masks,
        &landmarks,
        &read(&base.join("bounds_config.json"), 8 << 20)?,
    )?;
    let inputs = &original.proof["inputs"]["authored_rest"]["creator"];
    let mesh = registered(&edit.source_mesh, &inputs["Head.mesh"])?;
    let anchor = face_input::rest(model, &mesh)?;
    let source = space.state(&registered(&edit.source_state, &inputs["face-state.json"])?)?;
    let donor = edit
        .donor_state
        .as_ref()
        .map(|p| read(p, 8 << 20))
        .transpose()?;
    let donor_state = donor.as_ref().map(|d| space.state(d)).transpose()?;
    let donor_for_edit = || {
        donor_state
            .as_ref()
            .context("regional editing requires a donor state")
    };
    let mut state = if let Some(which) = &edit.study {
        let k = ["jaw", "brow", "cheek"]
            .iter()
            .position(|&q| q == which)
            .context("unknown regional profile")?;
        space
            .studies(&source, donor_for_edit()?)?
            .into_iter()
            .nth(k)
            .unwrap()
    } else {
        source.clone()
    };
    if !edit.regions.is_empty() {
        let regions = edit
            .regions
            .iter()
            .map(|(s, &x)| (s.as_str(), x))
            .collect::<Vec<_>>();
        state = space.blend_regions(&state, donor_for_edit()?, &regions)?;
    }
    if !edit.region_offsets_mm.is_empty() {
        let offsets = edit
            .region_offsets_mm
            .iter()
            .map(|(name, &mm)| (name.as_str(), Vec3::from_array(mm)))
            .collect::<Vec<_>>();
        state = space.translate_regions(&state, &offsets)?;
    }
    let (edits, mut controls) = points::edits(&space, &base, &edit.offsets_mm)?;
    if !edits.is_empty() {
        state = space.adjust_vertices(&state, &edits)?;
    }
    // Refine the measured brow on the already fitted face. Keep the same
    // local sensitivity and absolute coefficient limits as the primary fit.
    if !edit.brow_offsets_mm.is_empty() {
        ensure!(
            edit.brow_offsets_mm.iter().all(|(name, &offset)| checked_brow(name, offset)),
            "unsupported brow control"
        );
        let (brow, config) = points::edits(&space, &base, &edit.brow_offsets_mm)?;
        state = space.adjust_vertices(&state, &brow)?;
        controls = controls.or(config);
    }
    let old = space.transfer(&source, &source, &anchor)?;
    // Both of these smooth source fits were captured with geometry
    // detail disabled. Do not layer the field over an unverified export.
    let detail = if edit.skin_detail {
        let portrait = &original.proof["inputs"]["portrait"];
        ensure!(
            matches!(original.target.as_str(),
                "7800638a75d0a96cd8c0cbaabea7f41a3b8f8736219e940c45b57f2eae0761d4"
                | "7fa82ae0e60c357a3d67e35f9df802654dc3be8bedd77503c82d40ad80b14f57")
                && portrait["reference"] == "chr_0060"
                && portrait["tone_migration"]["reference"] == 60
                && sha(&original.part("skin.bc3")?) == "d3abbeb33d3751745485509cbffb015d7ef5aaf6395df92655a8b26896afbda2",
            "expected the registered smooth head and matching skin reference"
        );
        Some(identity::SkinDetail::read(
            &read(&base.join("hf_variants.binary"), 32 << 20)?,
            &masks,
            portrait["reference"].as_str().context("missing skin reference")?,
        )?)
    } else {
        None
    };
    let next = space.transfer_with_detail(&source, &state, &anchor, detail.as_ref())?;
    let edited_regions = source.coefficients() != state.coefficients();
    let changed = edited_regions || next.detail.is_some();
    ensure!(
        changed
            || !edit.measurements.is_empty()
            || edit.physique.is_some()
            || edit.mass_kg.is_some()
            || edit.toe_allowance_mm.is_some()
            || edit.local_skin.is_some()
            || edit.lip_contrast.is_some()
            || edit.complexion.is_some()
            || edit.hair_color.is_some()
            || edit.dye.is_some(),
        "empty identity edit"
    );
    let local_skin = edit.local_skin.as_ref()
        .map(|recipe| crate::feather::transfer_local(original, recipe))
        .transpose()?;
    let head = Head::read(&original.head, model)?;
    let mut points = head.points.clone();
    let mut blink_report = Value::Null;
    if changed {
        let offsets = head.offsets(model, |slot, i| next.meshes[slot][i] - anchor[slot][i])?;
        for (p, d) in points.iter_mut().zip(offsets) {
            *p += d;
        }
        surface::apply(&mut original.head, &head, model, &points)?;
        blink_report =
            blink::recalibrate(&mut original.head, &head.points, &points, model, &landmarks)?;
        if edited_regions {
            shift_pivots(&mut bind, model, &old, &next)?;
        }
    }
    let state_bytes: Vec<_> = state
        .coefficients()
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let state_sha = sha(&state_bytes);
    let (shift, mass_report) = edit.resize(original, &mut bind)?;
    if shift != Vec3::ZERO {
        surface::translate(&mut original.head, &mut points, shift)?;
    }
    for name in ["scalp.eohair", "hair.eom", "hair_alt.eom"] {
        let bytes = original.part(name)?;
        original.updated.insert(name.into(), bytes);
    }
    if changed || shift != Vec3::ZERO {
        scalp::refit(
            &mut original.updated,
            &head.points,
            &points,
            &head.triangles,
        )?;
    }
    let complexion = edit.tint(original, local_skin.as_ref())?;
    let lip_contrast = edit.lip_contrast.as_ref().map(|request| {
        let slot = edit.complexion.as_ref().map_or(pigment::BASELINE, |c| c.resident);
        crate::lip_transfer::apply(file.parent().context("recipe root")?, request, original, slot)
    }).transpose()?;
    for (&point, bytes) in bind.iter().zip(bind_bytes.chunks_exact_mut(12)) {
        ensure!(
            point.is_finite() && point.abs().max_element() < 3.,
            "invalid bind pivot"
        );
        surface::put(bytes, point);
    }
    let metrics = &next.measurements;
    let actor = &mut original.cast["actors"][0];
    let eyes = &mut actor["hero"]["eyes"];
    for i in 0..2 {
        let p = bind[7 + i];
        let radius = if edited_regions {
            metrics.globe_radius_mm[i] * 0.001
        } else {
            eyes[i][3].as_f64().context("eye radius")? as f32
        };
        eyes[i] = json!([p.x, p.y, p.z, radius]);
    }
    let c: &mut Value = &mut actor["hero"]["head_center"];
    let prev: [f32; 4] = serde_json::from_value(c.clone())?;
    let offset = (bind[7] + bind[8] - old_bind[7] - old_bind[8]) * 0.5;
    let center = Vec3::from_slice(&prev) + offset;
    let crown = head
        .skin_indices()
        .iter()
        .map(|&i| points[i].y)
        .fold(f32::NEG_INFINITY, f32::max);
    *c = json!([center.x, center.y, center.z, 2. * (crown - center.y)]);
    actor["name"] = json!(edit.name);
    let mut report = json!({
        "algorithm":"Earth Online Rust regional calibration and measurement transfer",
        "name":edit.name, "origin_cast":original.rest["cast_sha256"],"origin_head":original.target,
        "face_calibration":identity::SHA256,"solved_face":state_sha,
        "physique":edit.physique, "body_calibration":(!edit.measurements.is_empty() || edit.toe_allowance_mm.is_some()).then_some(eo_agents::dna::body::SHA256),
        "cooker_sha256":crate::pack::cooker_sha(), "complexion":complexion,
        "donor_state":donor.as_ref().map(|d|sha(d)), "profile":edit.study,"regions":edit.regions,
        "landmark_offsets_mm":edit.offsets_mm,"body_targets":edit.measurements,
        "mouth_mm":metrics.mouth_width_mm,"nose_mm":metrics.nose_width_mm,
        "globe_radius_mm":metrics.globe_radius_mm,"aperture_mm":metrics.aperture_mm,
        "neck_shift_m":shift.to_array(),"blink":blink_report,
    });
    if let Some(mass) = mass_report {
        report["mass_kg"] = json!(mass);
    }
    if let Some(mm) = edit.toe_allowance_mm {
        report["footwear"] = json!({
            "toe_allowance_mm": mm,
            "axis": "ankle to ball, projected on the ground",
            "source_sha256": actor["sha256"]["shoes.eom"],
            "sha256": sha(&original.updated["shoes.eom"]),
        });
    }
    if !edit.region_offsets_mm.is_empty() {
        report["region_offsets_mm"] = json!(edit.region_offsets_mm);
    }
    if !edit.brow_offsets_mm.is_empty() {
        report["brow_offsets_mm"] = json!(edit.brow_offsets_mm);
    }
    if let Some(surface) = &next.detail {
        report["skin_detail"] = json!({
            "reference":original.proof["inputs"]["portrait"]["reference"],
            "model":identity::DETAIL_SHA256, "applied_to":"smooth fitted rest",
            "moved":surface.moving, "peak_mm":surface.peak_mm, "p95_mm":surface.p95_mm,
            "original_control_and_reference":surface.before, "fitted_reference":surface.after,
        });
    }
    if let Some(report_lips) = lip_contrast {
        report["lip_contrast"] = report_lips;
    }
    if let Some(report_skin) = local_skin {
        report["local_skin"] = report_skin.record();
    }
    if let Some(config) = controls {
        report["sculpt_points_sha256"] = json!(config);
    }
    if let Some(color) = &edit.hair_color {
        let hair = pigment::hair_color(&color.crowd, color.resident)?;
        actor["hero"]["hair_rgb"] = hair["hair_rgb"].clone();
        report["hair_color"] = hair;
    }
    if let Some(palette) = edit.dye {
        // Reuse the verified maps after complexion transfer, if requested.
        for name in ["body.bc3", "crowd.rgba"] {
            if !original.updated.contains_key(name) {
                let bytes = original.part(name)?;
                original.updated.insert(name.into(), bytes);
            }
        }
        report["dye"] = dye::apply(palette, &original.proof["inputs"], &mut original.updated)?;
    }
    if let Some(request) = edit.iris {
        crate::iris::apply(file.parent().context("recipe root")?, &request, original)?;
    }
    println!("fitted {}", report);
    revise(original, bind_bytes, report, edited_regions)
}

fn revise(original: &mut Original, bind: Vec<u8>, report: Value, edited_regions: bool) -> Result<()> {
    // The exact bounds must reflect the edited crown and the unedited soles.
    // Load any unchanged parts against the original digest before rehashing.
    let eom = [
        "head.eom",
        "body.eom",
        "shoes.eom",
        "outfit.eom",
        "outfit_alt.eom",
        "hair.eom",
        "hair_alt.eom",
    ];
    let parts = original.proof["parts"]
        .as_object()
        .context("source parts")?;
    ensure!(parts.len() == eom.len(), "unexpected source parts");
    for name in eom {
        ensure!(
            parts.contains_key(name)
                && parts[name]["sha256"] == original.cast["actors"][0]["sha256"][name],
            "unverified source part {name}"
        );
        if name != "head.eom" && !original.updated.contains_key(name) {
            let bytes = original.part(name)?;
            original.updated.insert(name.into(), bytes);
        }
    }
    let source_proof = &mut original.proof;
    let old_head = original.target.clone();
    original.target = sha(&original.head);
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    let parts = source_proof["parts"]
        .as_object_mut()
        .context("source parts")?;
    for (name, record) in parts.iter_mut() {
        let n = record["vertices"].as_u64().context("part vertices")? as usize;
        let bytes = if name == "head.eom" {
            &original.head
        } else {
            &original.updated[name]
        };
        ensure!(
            (3..=1_000_000).contains(&n) && bytes.len() >= 16 + 52 * n,
            "part span"
        );
        record["sha256"] = json!(sha(bytes));
        for v in bytes[16..16 + 52 * n].chunks_exact(52) {
            let p = surface::xyz(v);
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    source_proof["geometry"]["bounds_m"] = json!([lo.to_array(), hi.to_array()]);
    source_proof["name"] = report["name"].clone();
    let body = source_proof["parts"]["body.eom"]["sha256"].clone();
    let inputs = &mut source_proof["inputs"];
    ensure!(
        inputs["authored_rest"]["head_sha256"] == old_head,
        "wrong source head"
    );
    let id = &mut inputs["identity"];
    if edited_regions {
        // Only facial calibration and the donor-neutral edit influence this
        // identity. Clothes, stature, hair, filenames and sampled pose never do.
        let basis = sha(format!("EO regional identity 1/{}", identity::SHA256).as_bytes());
        let state = report["solved_face"]
            .as_str()
            .context("missing calibrated state")?;
        let anchor = report["origin_head"]
            .as_str()
            .context("missing registered head")?;
        let signature = sha(format!("{anchor}/{state}").as_bytes());
        id["algorithm"] = json!("Earth Online regional MetaHuman face fit v1");
        id["generator_sha256"] = json!(basis);
        id["seed"] = json!(u64::from_str_radix(&signature[..16], 16)?);
        id["identity"] = json!(u64::from_str_radix(&signature[16..32], 16)?.max(1));
    }
    id["outputs"][0]["sha256"] = json!(original.target);
    id["outputs"][1]["sha256"] = body.clone();
    let bind_hash = sha(&bind);
    original.new_bind = Some(bind);
    original.rest["surfaces_sha256"] = json!(bind_hash);
    original.rest["source"]["head_identity"] = json!(original.target);
    original.rest["source"]["body_identity"] = body.clone();
    let record = &mut inputs["authored_rest"];
    record["head_sha256"] = json!(original.target);
    record["body_sha256"] = body;
    record["bind_sha256"] = json!(bind_hash);
    record["native_fit"] = report;
    let scalp = &mut inputs["scalp"];
    scalp["refit_sha256"] = json!(sha(include_bytes!("scalp.rs")));
    scalp["previous_sha256"] = scalp["sha256"].clone();
    scalp["sha256"] = json!(sha(&original.updated["scalp.eohair"]));
    let notes = source_proof["changes"].as_str().unwrap_or_default();
    source_proof["changes"] = json!(format!(
        "{notes} Earth Online applied the recorded native rest edit and refitted the attachments. The parent Creator files and original face rig remain the source."
    ));
    original
        .updated
        .insert("provenance.json".into(), pack::json(source_proof)?);
    Ok(())
}
