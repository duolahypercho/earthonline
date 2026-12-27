// SPDX-License-Identifier: Apache-2.0
//! Sparse pair residuals for the source expression rig. Sample the same
//! controls and fitted corner mapping as the single actions. The result
//! stores only the remaining motion, never a second copy of either action.
use crate::{control_names, mapping::Head};
use anyhow::{Context, Result, ensure};
use eo_agents::{
    dna::{Model, Surface},
    morphs::*,
};
use glam::Vec3;
use std::collections::BTreeMap;

const PAIRS: &[(usize, usize)] = &[
    (AK_MOUTH_FUNNEL, AK_MOUTH_PUCKER),
    (AK_MOUTH_PRESS_L, AK_MOUTH_PRESS_R),
    (AK_MOUTH_ROLL_UPPER, AK_MOUTH_ROLL_UPPER),
];

// Both press controls together affect the inner cheek and gum pocket as
// well as the seam. Keep the measured lip motion near the incisors and
// blend it out before it can move the deeper tissue through the teeth.
fn incisors(head: &Head) -> Result<Vec3> {
    let teeth = head
        .points
        .iter()
        .zip(&head.roles)
        .filter(|(_, role)| role[3] == 0x58 && role[0] == 180)
        .map(|(point, _)| point);
    let front = teeth
        .clone()
        .map(|point| point.z)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = Vec3::ZERO;
    let mut count = 0;
    for point in teeth.filter(|point| point.z >= front - 0.001) {
        sum += *point;
        count += 1;
    }
    ensure!(count > 0, "missing front teeth");
    Ok(sum / count as f32)
}

pub fn sample(model: &Model, head: &Head) -> Result<Vec<(u16, Vec<(u32, Vec3)>)>> {
    let rig = model.rig();
    let neutral = rig.neutral();
    let mut skin = model.skin();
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
    for (i, out) in rest.iter_mut().enumerate() {
        skin.deform(i, out)?;
    }
    let mut evaluate = |keys: &[(usize, f32)]| -> Result<Vec<Vec3>> {
        let mut raw = neutral.clone();
        for &(key, weight) in keys {
            let names = control_names(key);
            ensure!(!names.is_empty(), "unmapped expression key {key}");
            for name in names {
                let id = format!("CTRL_expressions.{name}");
                let i = rig
                    .definition()
                    .raw
                    .iter()
                    .position(|c| c == &id)
                    .with_context(|| format!("missing {id}"))?;
                raw[i] = weight;
            }
        }
        skin.pose(&raw)?;
        for (i, out) in posed.iter_mut().enumerate() {
            skin.deform(i, out)?;
        }
        head.transfer(model, &rest, &posed)
    };

    let mut single = BTreeMap::new();
    let mut result = Vec::with_capacity(PAIRS.len());
    let incisors = incisors(head)?;
    // In the rounded vowels the upper lip rolls back onto the teeth.
    // Use the middle of the operating range to locate that contact band.
    let rounded = evaluate(&[
        (AK_MOUTH_FUNNEL, 0.5),
        (AK_MOUTH_PUCKER, 0.5),
        (AK_MOUTH_ROLL_UPPER, 0.5),
    ])?;
    for &(a, b) in PAIRS {
        ensure!(a <= b && b < 128, "noncanonical pair {a}/{b}");
        let key = 0x8000 | (a << 8) | b;
        ensure!(!head.actions.contains(&key), "already authored pair {key}");
        for action in [a, b] {
            if let std::collections::btree_map::Entry::Vacant(slot) = single.entry(action) {
                slot.insert(evaluate(&[(action, 1.)])?);
            }
        }
        // Equal controls use 4w(1-w), which reaches one at half strength.
        // The product of distinct controls reaches one at the full pair.
        let joint = if a == b {
            evaluate(&[(a, 0.5)])?
        } else {
            evaluate(&[(a, 1.), (b, 1.)])?
        };
        let mut entries = Vec::new();
        for (i, &p) in joint.iter().enumerate() {
            let mut d = if a == b {
                p - single[&a][i] * 0.5
            } else {
                p - single[&a][i] - single[&b][i]
            };
            if a == AK_MOUTH_PRESS_L && b == AK_MOUTH_PRESS_R {
                let height = head.points[i].y + single[&a][i].y + single[&b][i].y;
                let t = ((0.004 - (height - incisors.y).abs()) / 0.002).clamp(0., 1.);
                d *= t * t * (3. - 2. * t);
            } else if a == AK_MOUTH_FUNNEL && b == AK_MOUTH_PUCKER {
                let clearance = head.points[i].z + rounded[i].z - incisors.z;
                let t = ((clearance + 0.001) / 0.004).clamp(0., 1.);
                d *= t * t * (3. - 2. * t);
            }
            ensure!(
                d.is_finite() && d.length() < 0.1,
                "bad pair {key}, vertex {i}"
            );
            if d.length() >= 0.000004 {
                entries.push((i as u32, d));
            }
        }
        ensure!(!entries.is_empty(), "empty pair {key}");
        result.push((key as u16, entries));
    }
    Ok(result)
}
