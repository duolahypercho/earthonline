// SPDX-License-Identifier: Apache-2.0
//! Little-endian regional calibration, separate from the indexed DNA reader.
//! The block layout is documented by Humanoit's MIT character-head converter.

use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use serde_json::Value;
use std::collections::HashSet;

pub(super) struct Region {
    pub name: String,
    pub center: DVec3,
    pub ids: Vec<usize>,
    pub weights: Vec<f32>,
    /// Mode-major. Each displacement is in the region's unrotated frame.
    pub modes: Vec<Vec<Vec3>>,
    pub min: Vec3,
    pub max: Vec3,
    pub angle_min: Vec3,
    pub angle_max: Vec3,
    pub scale: [f32; 2],
}

struct Blocks<'a>(&'a [u8]);

impl<'a> Blocks<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (bytes, rest) = self
            .0
            .split_at_checked(n)
            .context("truncated face calibration")?;
        self.0 = rest;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?) as usize)
    }

    fn name(&mut self) -> Result<&'a str> {
        let n = self.u32()?;
        ensure!((1..=128).contains(&n), "invalid PCA name length");
        Ok(std::str::from_utf8(self.take(n)?)?)
    }

    fn block(&mut self, width: usize, count: usize) -> Result<&'a [u8]> {
        ensure!(
            self.u32()? == width && self.u32()? == count,
            "PCA block dimensions"
        );
        self.take(width * count * 4)
    }

    fn points(&mut self, count: usize) -> Result<Vec<Vec3>> {
        self.take(count * 12)?
            .chunks_exact(12)
            .map(|v| {
                let p = Vec3::from_array(std::array::from_fn(|i| {
                    f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap())
                }));
                ensure!(
                    p.is_finite() && p.abs().max_element() < 1000.,
                    "invalid calibration point"
                );
                Ok(p)
            })
            .collect()
    }
}

pub(super) fn scalar(value: &Value) -> Result<f32> {
    let f = value.as_f64().context("expected a number")? as f32;
    ensure!(f.is_finite(), "non-finite face parameter");
    Ok(f)
}

/// Read the two measured columns we need (unedited reference and skin).
/// Unlike the shape model, this block ends with labels rather than bounds.
pub(super) fn skin_columns(data: &[u8], mask: &[f32], reference: &str) -> Result<[Vec<Vec3>; 2]> {
    const ROWS: usize = 17_060;
    const COLS: usize = 153;
    const JOINTS: usize = 870;
    let mut r = Blocks(data);
    for value in [0x8877_0001, 1, 1, 3, 30_705] {
        ensure!(r.u32()? == value, "incompatible surface model");
    }
    r.take(30_705 * 12)?;
    ensure!(r.name()? == "full", "expected a single surface region");
    let columns = r.block(ROWS * 3, COLS)?;
    let ids = r.block(ROWS, 1)?;
    let mut ids = Blocks(ids);
    let mut positions = Vec::with_capacity(ROWS);
    for (i, &value) in mask.iter().enumerate() {
        if value > 0. {
            ensure!(
                ids.u32()? == JOINTS + i,
                "surface rows disagree with the skin mask"
            );
            positions.push(i);
        }
    }
    ensure!(
        positions.len() == ROWS && ids.0.is_empty(),
        "missing surface rows"
    );
    let mut weights = Blocks(r.block(ROWS, 1)?);
    for _ in 0..ROWS {
        ensure!(
            weights.u32()? == 1f32.to_bits() as usize,
            "unexpected surface weight"
        );
    }
    ensure!(r.u32()? == COLS && r.u32()? == 0, "surface label count");
    let labels = (0..COLS).map(|_| r.name()).collect::<Result<Vec<_>>>()?;
    ensure!(
        r.0.is_empty() && labels.iter().collect::<HashSet<_>>().len() == COLS,
        "ambiguous surface labels"
    );
    ensure!(labels[0] == "chr_0001", "unrecognized neutral control");
    let index = labels
        .iter()
        .position(|&s| s == reference)
        .context("unregistered skin reference")?;
    let read = |column: usize| -> Result<Vec<Vec3>> {
        let mut stream = Blocks(&columns[12 * ROWS * column..]);
        let mut offsets = vec![Vec3::ZERO; mask.len()];
        for (&i, p) in positions.iter().zip(stream.points(ROWS)?) {
            ensure!(p.length() < 1., "surface detail exceeds calibration range");
            offsets[i] = p;
        }
        Ok(offsets)
    };
    Ok([read(0)?, read(index)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_truncated_and_nonfinite_positions() {
        let mut data = Vec::new();
        for v in [1.0f32, -2., 3.] {
            data.extend(v.to_le_bytes());
        }
        for n in 0..data.len() {
            assert!(Blocks(&data[..n]).points(1).is_err());
        }
        assert_eq!(Blocks(&data).points(1).unwrap(), [Vec3::new(1., -2., 3.)]);
        data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Blocks(&data).points(1).is_err());
    }
}

fn vector(value: &Value) -> Result<Vec3> {
    let v = value.as_array().context("expected XYZ bounds")?;
    ensure!(v.len() == 3, "expected three bounds");
    Ok(Vec3::new(scalar(&v[0])?, scalar(&v[1])?, scalar(&v[2])?))
}

pub(super) fn read(bytes: &[u8], bounds: &[u8], count: usize) -> Result<(Vec<Vec3>, Vec<Region>)> {
    let mut data = Blocks(bytes);
    ensure!(
        data.u32()? == 0x88770001 && data.u32()? == 1,
        "unknown regional PCA format"
    );
    let limits: Vec<Value> = serde_json::from_slice(bounds)?;
    ensure!(
        data.u32()? == 22 && limits.len() == 22,
        "expected 22 facial regions"
    );
    ensure!(
        data.u32()? == 3 && data.u32()? == count,
        "face PCA and DNA count mismatch"
    );
    let mean = data.points(count)?;
    let mut regions = Vec::new();
    let mut names = HashSet::new();
    let mut coverage = vec![0.; count];
    let mut total = 0;
    for bound in limits {
        let name = data.name()?.to_owned();
        ensure!(names.insert(name.clone()), "duplicate region {name}");
        let width = data.u32()?;
        let n = data.u32()?;
        ensure!(
            width % 3 == 0 && (1..=count).contains(&(width / 3)) && (1..=128).contains(&n),
            "invalid PCA dimensions for {name}"
        );
        let size = width / 3;
        let mut modes = Vec::with_capacity(n);
        for _ in 0..n {
            modes.push(data.points(size)?);
        }
        total += n;
        let mut ids = Vec::with_capacity(size);
        for id in data.block(size, 1)?.chunks_exact(4) {
            let i = u32::from_le_bytes(id.try_into()?) as usize;
            ensure!(
                i < count && ids.last().is_none_or(|&last| last < i),
                "invalid indices in {name}"
            );
            ids.push(i);
        }
        let mut weights = Vec::with_capacity(size);
        for (&i, bytes) in ids.iter().zip(data.block(size, 1)?.chunks_exact(4)) {
            let weight = f32::from_le_bytes(bytes.try_into()?);
            ensure!((0. ..=1.).contains(&weight), "invalid blend in {name}");
            coverage[i] += weight;
            weights.push(weight);
        }
        let labels = u64::from_le_bytes(data.take(8)?.try_into()?);
        ensure!(labels == n as u64, "mode label count mismatch in {name}");
        for i in 0..n {
            ensure!(
                data.name()? == format!("pca {i}"),
                "mode order mismatch in {name}"
            );
        }
        let center = ids.iter().map(|&i| mean[i].as_dvec3()).sum::<DVec3>() / size as f64;
        let values = bound.as_array().context("expected region bounds")?;
        ensure!(values.len() == 6, "invalid bounds for {name}");
        let min = vector(&values[0])?;
        let max = vector(&values[1])?;
        let angle_min = vector(&values[2])?;
        let angle_max = vector(&values[3])?;
        let scale = [scalar(&values[4])?, scalar(&values[5])?];
        ensure!(
            min.cmple(max).all()
                && angle_min.cmple(angle_max).all()
                && scale[0] > 0.
                && scale[0] <= scale[1],
            "inverted bounds for {name}"
        );
        regions.push(Region {
            name,
            center,
            ids,
            weights,
            modes,
            min,
            max,
            angle_min,
            angle_max,
            scale,
        });
    }
    ensure!(
        data.0.is_empty() && total == 1198,
        "incomplete or trailing face calibration"
    );
    ensure!(
        coverage.iter().all(|v| (v - 1.).abs() < 1e-5),
        "regional weights must partition every point"
    );
    Ok((mean, regions))
}
