// SPDX-License-Identifier: Apache-2.0
//! Offline neutral face authoring with the regional 5.9 geometry and bind
//! pose calibration. Faces share one DNA topology. Keep the calibration and
//! the artist's state files private. The runtime only needs the cooked result.
//!
//! The calibration begins with global joint centers, then head skin, teeth,
//! left globe and right globe. Meshes outside those four surfaces follow the
//! corresponding source attachments. Coordinates are DNA centimeters, with
//! +X to the subject's left, +Y up and +Z forward.
//!
//! Regional calibration layout and projection informed by Humanoit (MIT),
//! Copyright (c) 2026 Avetis Zakharyan and Humanoit contributors.
//! See THIRD_PARTY_NOTICES.md.

mod anatomy;
mod detail;
mod pca;
mod solve;
mod transfer;

use super::Model;
use anyhow::{Context, Result, ensure};
use glam::{DVec3, EulerRot, Quat, Vec3};
use pca::Region;
use serde_json::Value;
use sha2::{Digest, Sha256};

pub use anatomy::Measurements;
pub use detail::{DETAIL_SHA256, DetailMetrics, SkinDetail};

const MASK_SHA256: &str = "e378f4e958715f38229211b30beaae9f340d7699de2a7d7ae0cafc2ba2c2eaae";

const HEAD: usize = 0;
const TEETH: usize = 1;
const EYES: [usize; 2] = [3, 4];

/// Exact UE 5.9 private geo_and_bindpose.pca.
pub const SHA256: &str = "e6ab11ccd00be644d51b5234bebcb6fa62cdb34e5b6b91925c66a63db3c3ed2e";

const LAYOUT: [(&str, usize); 9] = [
    ("head_lod0_mesh", 24049),
    ("teeth_lod0_mesh", 4246),
    ("saliva_lod0_mesh", 660),
    ("eyeLeft_lod0_mesh", 770),
    ("eyeRight_lod0_mesh", 770),
    ("eyeshell_lod0_mesh", 552),
    ("eyelashes_lod0_mesh", 2144),
    ("eyeEdge_lod0_mesh", 268),
    ("cartilage_lod0_mesh", 386),
];

/// Unposed geometry in [Model::meshes] order. A UV split still has a
/// single position. Joint centers are global, in the same units as the mesh.
pub struct FaceFit {
    pub meshes: Vec<Vec<Vec3>>,
    pub joints: Vec<Vec3>,
    pub measurements: Measurements,
    /// Body registration residual above the neck, in millimeters.
    /// Present for [FaceSpace::transfer].
    pub registration_rms_mm: Option<f32>,
    /// Measured surface adjustment, only for opted-in smooth sources.
    pub detail: Option<DetailMetrics>,
}

pub struct FaceSpace<'a> {
    model: &'a Model,
    mean: Vec<Vec3>,
    regions: Vec<Region>,
    marks: anatomy::Landmarks,
    skin_mask: Vec<f32>,
    eye_joints: [usize; 2],
    attachments: Vec<transfer::Attachment>,
}

#[derive(Clone)]
struct Transform {
    center: Vec3,
    rotation: Quat,
    scale: f32,
    modes: Vec<f32>,
}

/// Complete ordered Creator state. A state can be saved with
/// [FaceState::coefficients] and reloaded with [FaceSpace::state].
#[derive(Clone)]
pub struct FaceState(Vec<Transform>);

impl FaceState {
    pub fn coefficients(&self) -> Vec<f32> {
        let mut values = vec![self.0.len() as f32];
        for t in &self.0 {
            values.push(t.scale);
            values.extend(t.rotation.to_array());
            values.extend(t.center.to_array());
            values.push(t.modes.len() as f32);
            values.extend(&t.modes);
        }
        values
    }
}

fn checked(t: &Transform, r: &Region) -> Result<()> {
    let (z, y, x) = t.rotation.to_euler(EulerRot::ZYX);
    let angles = Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees());
    ensure!(
        t.center.cmpge(r.min).all()
            && t.center.cmple(r.max).all()
            && angles.cmpge(r.angle_min).all()
            && angles.cmple(r.angle_max).all()
            && (r.scale[0]..=r.scale[1]).contains(&t.scale),
        "transform outside measured bounds for {}",
        r.name
    );
    ensure!(
        t.modes.len() == r.modes.len()
            && t.modes.iter().all(|x| x.abs() <= 3.)
            && t.modes.iter().map(|x| x * x).sum::<f32>() <= 36.,
        "coefficient envelope exceeded for {}",
        r.name
    );
    Ok(())
}

impl<'a> FaceSpace<'a> {
    /// Import the verified local geo_and_bindpose.pca, masks_face.json,
    /// face_landmarks.json and bounds_config.json alongside the LOD0 model.
    pub fn read(
        model: &'a Model,
        pca_bytes: &[u8],
        masks_face_json: &[u8],
        face_landmarks_json: &[u8],
        bounds_config_json: &[u8],
    ) -> Result<Self> {
        for (name, bytes, hash) in [
            ("geo_and_bindpose.pca", pca_bytes, SHA256),
            ("masks_face.json", masks_face_json, MASK_SHA256),
            (
                "face_landmarks.json",
                face_landmarks_json,
                "0c1d1e3afe6a7d4e666a2d300cd7f003682dea06c64c70c2aece5c837a829015",
            ),
            (
                "bounds_config.json",
                bounds_config_json,
                "bd300b0f459500c0afc1f13b417b1d505258d727b411e025c99d860811f5e5ba",
            ),
        ] {
            ensure!(
                Sha256::digest(bytes)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
                    == hash,
                "unverified face calibration input {name}"
            );
        }
        let def = model.rig().definition();
        let meshes = model.meshes();
        ensure!(
            model.level() == 0
                && def.joints.len() == 870
                && meshes.len() == LAYOUT.len()
                && meshes
                    .iter()
                    .zip(LAYOUT)
                    .all(|(m, (name, n))| m.name == name && m.positions.len() == n),
            "expected the complete face LOD0 topology"
        );
        let count = def.joints.len()
            + [HEAD, TEETH, EYES[0], EYES[1]]
                .iter()
                .map(|&slot| meshes[slot].positions.len())
                .sum::<usize>();
        let (mean, regions) = pca::read(pca_bytes, bounds_config_json, count)?;
        let mut at = def.joints.len();
        for slot in [HEAD, TEETH, EYES[0], EYES[1]] {
            let points = &meshes[slot].positions;
            ensure!(
                mean[at..at + points.len()]
                    .iter()
                    .zip(points)
                    .all(|(p, q)| p.distance(*q) < 0.025),
                "PCA calibration does not match {}",
                meshes[slot].name
            );
            at += points.len();
        }
        let eye = |name: &str| {
            def.joints
                .iter()
                .position(|n| n == name)
                .context("missing eye pivot")
        };
        let eye_joints = [eye("FACIAL_L_Eye")?, eye("FACIAL_R_Eye")?];
        let marks = anatomy::Landmarks::read(face_landmarks_json)?;
        let skin_mask = transfer::mask(masks_face_json)?;
        let attachments = transfer::attachments(model);
        Ok(Self {
            model,
            mean,
            regions,
            marks,
            skin_mask,
            eye_joints,
            attachments,
        })
    }

    pub fn neutral(&self) -> FaceState {
        FaceState(
            self.regions
                .iter()
                .map(|r| Transform {
                    center: r.center.as_vec3(),
                    rotation: Quat::IDENTITY,
                    scale: 1.,
                    modes: vec![0.; r.modes.len()],
                })
                .collect(),
        )
    }

    /// Named head-surface points suitable for [Self::adjust].
    pub fn landmark(&self, name: &str) -> Option<usize> {
        self.marks.points.get(name).copied()
    }

    /// Read the Creator face-state JSON with its ordered coefficient vector.
    /// The exported landmark observations can be in a separate body frame.
    pub fn state(&self, bytes: &[u8]) -> Result<FaceState> {
        let json: Value = serde_json::from_slice(bytes)?;
        let values = json["coefficients"]
            .as_array()
            .context("missing face coefficients")?;
        let mut entries = values.iter();
        let mut read = || pca::scalar(entries.next().context("truncated face coefficients")?);
        ensure!(
            read()? == self.regions.len() as f32,
            "face region count mismatch"
        );
        let mut state = Vec::new();
        for region in &self.regions {
            let scale = read()?;
            let rotation = Quat::from_xyzw(read()?, read()?, read()?, read()?);
            ensure!(
                (rotation.length_squared() - 1.).abs() < 1e-4,
                "non-unit regional rotation"
            );
            let center = Vec3::new(read()?, read()?, read()?);
            ensure!(
                read()? == region.modes.len() as f32,
                "mode count mismatch in {}",
                region.name
            );
            let modes = (0..region.modes.len())
                .map(|_| read())
                .collect::<Result<_>>()?;
            let t = Transform {
                center,
                rotation,
                scale,
                modes,
            };
            checked(&t, region)?;
            state.push(t);
        }
        ensure!(entries.next().is_none(), "trailing face coefficients");
        Ok(FaceState(state))
    }

    /// Blend complete identities, retaining the receiver's neck.
    pub fn blend(&self, a: &FaceState, b: &FaceState, amount: f32) -> Result<FaceState> {
        let regions = self
            .regions
            .iter()
            .filter(|r| r.name != "neck")
            .map(|r| (r.name.as_str(), amount))
            .collect::<Vec<_>>();
        self.blend_regions(a, b, &regions)
    }

    /// Mix region parameters before projection. A region's translation,
    /// rotation, scale and coefficients all share the same donor fraction.
    pub fn blend_regions(
        &self,
        a: &FaceState,
        b: &FaceState,
        regions: &[(&str, f32)],
    ) -> Result<FaceState> {
        let mut result = a.clone();
        let mut used = std::collections::HashSet::new();
        for &(name, mix) in regions {
            ensure!(
                (0. ..=1.).contains(&mix) && name != "neck" && used.insert(name),
                "invalid blend for {name}"
            );
            let i = self
                .regions
                .iter()
                .position(|r| r.name == name)
                .context("unknown face region")?;
            let x = &mut result.0[i];
            let y = &b.0[i];
            if mix == 0. {
                continue;
            }
            if mix == 1. {
                *x = y.clone();
                continue;
            }
            x.center = x.center.lerp(y.center, mix);
            x.rotation = x.rotation.slerp(y.rotation, mix).normalize();
            x.scale += (y.scale - x.scale) * mix;
            for (v, w) in x.modes.iter_mut().zip(&y.modes) {
                *v += (w - *v) * mix;
            }
            checked(x, &self.regions[i])?;
        }
        Ok(result)
    }

    fn project(&self, state: &FaceState) -> Result<Vec<Vec3>> {
        let mut surface = vec![DVec3::ZERO; self.mean.len()];
        for (r, t) in self.regions.iter().zip(&state.0) {
            checked(t, r)?;
            let mut local = r
                .ids
                .iter()
                .map(|&i| self.mean[i].as_dvec3() - r.center)
                .collect::<Vec<_>>();
            for (mode, &value) in r.modes.iter().zip(&t.modes) {
                if value == 0. {
                    continue;
                }
                for (p, &axis) in local.iter_mut().zip(mode) {
                    *p += axis.as_dvec3() * f64::from(value);
                }
            }
            let rotation = t.rotation.as_dquat().normalize();
            for ((&i, &weight), p) in r.ids.iter().zip(&r.weights).zip(local) {
                let q = t.center.as_dvec3() + rotation * p * f64::from(t.scale);
                surface[i] += q * f64::from(weight);
            }
        }
        Ok(surface.into_iter().map(|p| p.as_vec3()).collect())
    }
}
