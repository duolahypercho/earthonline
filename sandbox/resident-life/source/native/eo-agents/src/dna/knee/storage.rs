// SPDX-License-Identifier: Apache-2.0
use super::{Data, FIRST, KneeWeight, Knees, Response, THIGHS};
use anyhow::{Context, Result, ensure};
use glam::{Quat, Vec2, Vec3};
use sha2::{Digest, Sha256};

const RECORD: usize = 10;
const HEADER: usize = 12;
const MAX_ROWS: usize = u16::MAX as usize + 1;
const MAX_METADATA: usize = 32 << 10;
const MAX_RECORDS: usize = 16_384;

pub(super) fn hash(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

pub(super) fn bind_hash(bind: &[Vec3; 55]) -> [u8; 32] {
    let mut h = Sha256::new();
    for p in bind {
        for v in p.to_array() {
            h.update(v.to_le_bytes());
        }
    }
    h.finalize().into()
}

fn word(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize
}

fn scalar(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes[..4].try_into().unwrap())
}

pub(super) fn point(row: &[u8]) -> Vec3 {
    Vec3::new(scalar(row), scalar(&row[4..]), scalar(&row[8..]))
}

pub(super) fn uv(row: &[u8]) -> Vec2 {
    Vec2::new(scalar(&row[24..]), scalar(&row[28..]))
}

pub(super) struct Body<'a> {
    pub count: usize,
    rows: &'a [u8],
    faces: &'a [u8],
}

impl<'a> Body<'a> {
    pub fn read(bytes: &'a [u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= 16 && bytes.starts_with(b"EOH1"),
            "expected authored body"
        );
        let count = word(&bytes[4..]);
        let indices = word(&bytes[8..]);
        ensure!(
            (3..=MAX_ROWS).contains(&count)
                && (3..=600_000).contains(&indices)
                && indices.is_multiple_of(3)
                && word(&bytes[12..]) == 0
                && bytes.len() == 16 + count * 52 + indices * 4,
            "invalid body size"
        );
        let (rows, faces) = bytes[16..].split_at(count * 52);
        let body = Self { count, rows, faces };
        for row in body.rows() {
            ensure!(
                row[51] == 0x52
                    && point(row).abs().max_element() < 3.
                    && point(row).is_finite()
                    && point(&row[12..]).is_normalized()
                    && uv(row).is_finite()
                    && uv(row).abs().max_element() < 1.001
                    && row[40..44].iter().all(|&j| j < 55)
                    && row[44..48].iter().map(|&w| u16::from(w)).sum::<u16>() == 255,
                "invalid packed body vertex"
            );
        }
        ensure!(
            body.faces().all(|f| f.iter().all(|&i| i < count)
                && f[0] != f[1]
                && f[1] != f[2]
                && f[2] != f[0]),
            "invalid body face"
        );
        Ok(body)
    }

    pub fn rows(&self) -> impl Iterator<Item = &'a [u8]> + '_ {
        self.rows.chunks_exact(52)
    }

    pub fn faces(&self) -> impl Iterator<Item = [usize; 3]> + '_ {
        self.faces
            .chunks_exact(12)
            .map(|t| [word(t), word(&t[4..]), word(&t[8..])])
    }
}

/// Body-only. Keep rigid feet and all mixed pelvis rows untouched.
pub(super) fn support(row: &[u8], bind: &[Vec3; 55]) -> Option<(usize, [f32; 2], f32)> {
    for (side, &thigh) in THIGHS.iter().enumerate() {
        let r = point(row).distance(bind[thigh + 1]);
        if r >= 0.21 {
            continue;
        }
        let mut parent = [0.; 2];
        for (&joint, &weight) in row[40..44].iter().zip(&row[44..48]) {
            if weight > 0 && (thigh..=thigh + 1).contains(&(joint as usize)) {
                parent[joint as usize - thigh] += weight as f32 / 255.;
            }
        }
        if parent[0] + parent[1] >= 0.9999 {
            let x = ((0.21 - r) / 0.06).clamp(0., 1.);
            let fade = x * x * (3. - 2. * x);
            return (fade >= 0.5 / 255.).then_some((side, parent, fade));
        }
    }
    None
}

impl Knees {
    pub(super) fn validate(&self, body: &Body<'_>, bind: &[Vec3; 55]) -> Result<()> {
        ensure!(
            self.weights.len() == body.count
                && self.data.dna != [0; 32]
                && self.data.bind == bind_hash(bind)
                && bind
                    .iter()
                    .all(|v| v.is_finite() && v.abs().max_element() < 3.),
            "wrong knee binding"
        );
        for (side, leg) in self.data.legs.iter().enumerate() {
            let slot = THIGHS[side];
            let knee = bind[slot + 1];
            ensure!(
                Vec3::from_array(leg.knee) == knee
                    && leg
                        .drivers
                        .iter()
                        .all(|&q| Quat::from_array(q).is_normalized())
                    && leg.helpers[1].response == [Response::IDENTITY; 5],
                "wrong knee frame"
            );
            leg.curve.validate()?;
            for (i, helper) in leg.helpers.iter().enumerate() {
                let p = Vec3::from_array(helper.pivot);
                ensure!(
                    p.is_finite()
                        && p.distance(knee) < 0.28
                        && (i < 2 || (0.015..0.12).contains(&p.distance(knee)))
                        && Quat::from_array(helper.orientation).is_normalized(),
                    "invalid helper rest frame"
                );
                for r in &helper.response {
                    ensure!(
                        Vec3::from_array(r.translation).is_finite()
                            && Vec3::from_array(r.translation).abs().max_element() < 0.1
                            && Quat::from_array(r.rotation).is_normalized()
                            && Vec3::from_array(r.scale).is_finite()
                            && Vec3::from_array(r.scale).abs().max_element() < 1.,
                        "invalid helper response"
                    );
                }
                ensure!(
                    i == 1 || helper.response.iter().any(|r| *r != Response::IDENTITY),
                    "empty helper response"
                );
            }
        }
        let mut populated = [0; 2];
        for (row, packed) in body.rows().zip(&self.weights) {
            let eligible = support(row, bind);
            let Some(w) = packed else {
                ensure!(eligible.is_none(), "missing knee row");
                continue;
            };
            let (side, _, fade) = eligible.context("unexpected knee row")?;
            let first = FIRST + 4 * side as u8;
            let thigh = THIGHS[side] as u8;
            let mut total = 0u16;
            let mut helper_mass = 0u16;
            for (i, (&j, &v)) in w.joints.iter().zip(&w.weights).enumerate() {
                if v == 0 {
                    ensure!(j == 0, "nonzero padding lane");
                    continue;
                }
                ensure!(!w.joints[..i].contains(&j), "duplicate knee lane");
                if (first..first + 4).contains(&j) {
                    helper_mass += u16::from(v);
                } else {
                    ensure!(j == thigh || j == thigh + 1, "wrong knee palette index");
                }
                total += u16::from(v);
            }
            ensure!(
                total == 255 && helper_mass > 0 && (helper_mass as f32 / 255. - fade).abs() <= 0.04,
                "wrong knee weight sum or fade"
            );
            populated[side] += 1;
        }
        ensure!(
            populated.iter().all(|&count| count > 0)
                && populated.iter().sum::<usize>() <= MAX_RECORDS,
            "incomplete or excessive knee support"
        );
        Ok(())
    }

    /// Compact metadata followed by sparse fixed-width records. The tail
    /// detects accidental corruption. A registered external digest
    /// still owns the identity and provenance of this optional sidecar.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let meta = serde_json::to_vec(&self.data)?;
        let count = self.weights.iter().flatten().count();
        ensure!(
            meta.len() <= MAX_METADATA && count <= MAX_RECORDS,
            "knee payload too large"
        );
        let mut out = Vec::with_capacity(HEADER + meta.len() + count * RECORD + 32);
        out.extend_from_slice(b"EOK1");
        out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&(count as u32).to_le_bytes());
        out.extend_from_slice(&meta);
        for (i, w) in self.weights.iter().enumerate() {
            if let Some(w) = w {
                out.extend_from_slice(&u16::try_from(i)?.to_le_bytes());
                out.extend_from_slice(&w.joints);
                out.extend_from_slice(&w.weights);
            }
        }
        out.extend_from_slice(&hash(&out));
        Ok(out)
    }

    /// Validate against the exact fitted body bytes and full authored bind.
    /// Never accept an incomplete or foreign replacement as a partial result.
    pub fn decode(bytes: &[u8], fitted_body: &[u8], fitted_bind: &[Vec3; 55]) -> Result<Self> {
        ensure!(
            bytes.len() >= HEADER + 32 && bytes.starts_with(b"EOK1"),
            "invalid knee header"
        );
        let meta = word(&bytes[4..]);
        let count = word(&bytes[8..]);
        ensure!(
            meta <= MAX_METADATA
                && count <= MAX_RECORDS
                && bytes.len() == HEADER + meta + count * RECORD + 32,
            "invalid knee payload size"
        );
        let (payload, checksum) = bytes.split_at(bytes.len() - 32);
        ensure!(hash(payload) == checksum, "wrong knee payload digest");
        let data: Data = serde_json::from_slice(&bytes[HEADER..HEADER + meta])?;
        let body = Body::read(fitted_body)?;
        ensure!(data.body == hash(fitted_body), "wrong knee body identity");
        let mut weights = vec![None; body.count];
        let mut prev = None;
        for row in payload[HEADER + meta..].chunks_exact(RECORD) {
            let index = usize::from(u16::from_le_bytes([row[0], row[1]]));
            ensure!(
                index < weights.len() && prev.is_none_or(|p| p < index),
                "invalid knee row index"
            );
            weights[index] = Some(KneeWeight {
                joints: row[2..6].try_into().unwrap(),
                weights: row[6..10].try_into().unwrap(),
            });
            prev = Some(index);
        }
        let result = Self { data, weights };
        result.validate(&body, fitted_bind)?;
        Ok(result)
    }
}
