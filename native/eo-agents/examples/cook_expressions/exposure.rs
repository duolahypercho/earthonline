// SPDX-License-Identifier: Apache-2.0
//! Keep the lips clear of fitted incisors during speech and smiles. Sample the
//! registered source controls in isolation, then add that motion to the
//! corresponding authored side. No enamel, tongue or jaw rows are changed.
use eo_agents::{
    dna::{Model, Surface},
    morphs::{AK_MOUTH_SMILE_L, AK_MOUTH_SMILE_R, AK_MOUTH_UPPER_UP_L, AK_MOUTH_UPPER_UP_R},
};
use crate::{
    mapping::Head,
    surface::{orientation, put, weighted_turn, xyz},
};
use anyhow::{Context, Result, ensure};
use glam::{Vec3, Vec4};
use serde_json::{Value, json};

const ROLL: f32 = 0.35;
const FORWARD: f32 = 0.2625;
// A lifted upper lip has to clear the curved front of the arch even
// when the smile and rounded-vowel controls are both changing.
const LIFT_ROLL: f32 = 1.;

pub fn sample(bytes: &mut [u8], head: &Head, model: &Model) -> Result<Value> {
    let rig = model.rig();
    let mut skin = model.skin();
    let neutral = rig.neutral();
    let mut rest = Surface::default();
    let mut posed = Surface::default();
    let mesh = model.meshes().first().context("missing source head")?;
    let ids = head.skin_indices();
    ensure!(
        mesh.name == "head_lod0_mesh" && mesh.corners.len() == ids.len(),
        "wrong smile source"
    );
    skin.pose(&neutral)?;
    skin.deform(0, &mut rest)?;
    let count = head.points.len();
    let start = 16 + 52 * count + 12 * head.triangles.len();
    let (points, deltas) = bytes
        .split_at_mut_checked(start)
        .context("missing smile actions")?;
    ensure!(deltas.len().is_multiple_of(32), "truncated smile action");
    let groups = head.normal_groups(model);
    let mut changed = [0; 4];
    let mut min_area = f32::INFINITY;
    for (side, (key, suffix, roll, forward)) in [
        (AK_MOUTH_SMILE_L, "L", ROLL, FORWARD),
        (AK_MOUTH_SMILE_R, "R", ROLL, FORWARD),
        (AK_MOUTH_UPPER_UP_L, "L", LIFT_ROLL, 0.),
        (AK_MOUTH_UPPER_UP_R, "R", LIFT_ROLL, 0.),
    ]
        .into_iter()
        .enumerate()
    {
        ensure!(head.actions.contains(&key), "missing authored lip side");
        let mut input = neutral.clone();
        for (name, value) in [
            ("mouthUpperLipRollOut", roll),
            ("mouthLipsTowardsD", forward),
        ] {
            let name = format!("CTRL_expressions.{name}{suffix}");
            let slot = rig
                .definition()
                .raw
                .iter()
                .position(|s| s == &name)
                .with_context(|| format!("missing {name}"))?;
            input[slot] = value;
        }
        skin.pose(&input)?;
        skin.deform(0, &mut posed)?;
        let mut before = head.points.clone();
        let mut after = head.points.clone();
        let mut mapped = vec![false; count];
        for d in deltas.chunks_exact(32) {
            if u32::from_le_bytes(d[4..8].try_into()?) as usize != key {
                continue;
            }
            let i = u32::from_le_bytes(d[..4].try_into()?) as usize;
            ensure!(
                i < count && !mapped[i],
                "duplicate or out-of-range smile row"
            );
            mapped[i] = true;
            before[i] += xyz(&d[8..]);
            after[i] = before[i];
        }
        for (&i, corner) in ids.iter().zip(&mesh.corners) {
            let j = corner.position as usize;
            let v = (posed.positions[j] - rest.positions[j]) * 0.01;
            ensure!(
                v.is_finite() && v.length() < 0.02,
                "invalid source lip response"
            );
            if v == Vec3::ZERO {
                continue;
            }
            if !mapped[i] {
                // The legacy lift is sparse. Never invent a row or silently
                // discard a meaningful source excursion outside its support.
                ensure!(
                    side >= 2 && v.length() < 0.00005,
                    "lip sample outside supported rows"
                );
                continue;
            }
            after[i] += v;
        }
        let mut turns = vec![Vec4::ZERO; count];
        for tri in &head.triangles {
            if !tri.iter().all(|&i| head.roles[i][3] == 0x11) {
                continue;
            }
            let normal = |p: &[Vec3]| {
                let [a, b, c] = tri.map(|i| p[i]);
                (b - a).cross(c - a)
            };
            let a = normal(&before);
            let b = normal(&after);
            if a.length_squared() < 1e-23 {
                ensure!(a == b, "degenerate smile face");
                continue;
            }
            if a != b {
                let ratio = b.length() / a.length();
                ensure!(
                    ratio >= 0.20 && a.dot(b) > 0.,
                    "source lip action turns over {tri:?}"
                );
                min_area = min_area.min(ratio);
            }
            let delta = weighted_turn(a, b)?;
            for &i in tri {
                turns[groups[i]] += delta;
            }
        }
        for d in deltas.chunks_exact_mut(32) {
            if u32::from_le_bytes(d[4..8].try_into()?) as usize != key {
                continue;
            }
            let i = u32::from_le_bytes(d[..4].try_into()?) as usize;
            if head.roles[i][3] != 0x11 {
                continue;
            }
            let delta = after[i] - before[i];
            let turn = orientation(turns[groups[i]]);
            if delta == Vec3::ZERO && turn == glam::Quat::IDENTITY {
                continue;
            }
            let normal = xyz(&points[16 + 52 * i + 12..]);
            let base = normal + xyz(&d[20..]);
            // Some legacy lift rows store non-unit shading normals.
            // Turn the actual unit direction before writing a new residual.
            let lifted = if side >= 2 {
                base.try_normalize().context("missing lift normal")?
            } else {
                base
            };
            let dn = turn * lifted - normal;
            let dp = xyz(&d[8..]) + delta;
            ensure!(
                dn.is_finite() && dn.length() <= 2.001 && dp.is_finite() && dp.length() < 0.1,
                "invalid adjusted smile"
            );
            put(&mut d[8..], dp);
            put(&mut d[20..], dn);
            changed[side] += 1;
        }
    }
    ensure!(
        changed.iter().all(|&n| n > 0) && min_area.is_finite(),
        "missing source lip motion"
    );
    Ok(
        json!({"roll_out": ROLL, "lower_forward": FORWARD, "rows": &changed[..2],
        "lift_roll_out": LIFT_ROLL, "lift_rows": &changed[2..],
        "min_single_area_fraction": min_area}),
    )
}
