// SPDX-License-Identifier: Apache-2.0
//! Measured portrait shirt, after the ankle opening and before the lining.
//! Preserve the source chart and wrist support on the same visible surface.

use super::{HeroVertexExtra, Mesh, ease, transport};
use crate::pose_pool::{J_L_UARM, J_R_UARM, J_SPINE2};
use glam::Vec3;

// Coordinates and displacements are in shirt lengths, measured up from the
// hem. The panels hang from the armholes and bridge the hollow at the waist.
// Broader, shallower relief at the back lets the cloth fall from the shoulders.
fn drape(p: Vec3, upper: f32) -> Vec3 {
    let Vec3 { x, y, z } = p;
    let support = ease((upper - y) / 0.13);
    let waist = ease((y - 0.08) / 0.31) * support;
    let bunch = ease(y / 0.095) * ease((0.19 - y) / 0.11);
    let width = 0.018 * support + 0.165 * waist + 0.035 * bunch;
    let depth = 0.051 * support + 0.19 * waist + 0.037 * bunch;

    // A ridge with a shallow trough on each side. Vary the slope and span
    // across the front so the compression folds break up toward the flanks.
    let crease = |d: f32, width: f32| {
        let q = (d / width).powi(2);
        (1. - 2. * q) * (-q).exp()
    };
    let folds = 0.009 * crease(y - 0.095 - 0.47 * x * x + 0.09 * x, 0.050)
        + 0.009 * crease(y - 0.195 - 0.22 * x - 0.24 * x * x, 0.056)
        + 0.006 * crease(y - 0.29 + 0.39 * x - 0.1 * x * x, 0.054);
    let front = ease((z + 0.17) / 0.33);
    let fall = 0.0025 * (30. * x + 2. * y + 0.7 * (7. * y + 9. * x).sin()).sin();
    let slack = 0.002 * ease((0.27 - y) / 0.08);
    let ripple =
        (folds * (0.50 + 0.50 * front) + fall + slack) * ease(y / 0.07) * ease((upper - y) / 0.17);
    let drop = (0.005 + 0.003 * (9. * x + 3. * z).sin()) * ease((0.23 - y) / 0.19);
    Vec3::new(x * width, -drop, z * depth - 0.016 * waist)
        + ripple * Vec3::new(x, 0., z).normalize_or_zero()
}

fn shirt(extra: &HeroVertexExtra) -> bool {
    matches!(extra.attrs, [127, _, _, 0x59]) && extra.morph_vertex == u32::MAX
}

struct Panel {
    hem: f32,
    length: f32,
    upper: f32,
    span: f32,
    chest: f32,
    bridge: f32,
}

impl Panel {
    fn measure(mesh: &Mesh, bind: &[[f32; 3]]) -> Option<Self> {
        let points = || {
            mesh.tier
                .vertices
                .iter()
                .zip(&mesh.extra)
                .filter(|(_, e)| shirt(e))
        };
        let mut hem = f32::MAX;
        let mut collar = f32::MIN;
        let mut arm = f32::MAX;
        for (v, _) in points() {
            let y = v.pos[1];
            hem = hem.min(y);
            collar = collar.max(y);
            if v.joints
                .into_iter()
                .zip(v.weights)
                .any(|(j, w)| w > 0 && matches!(usize::from(j), J_L_UARM | J_R_UARM))
            {
                arm = arm.min(y);
            }
        }
        let length = collar - hem;
        if !(0.35..=0.90).contains(&length) {
            return None;
        }
        let upper = ((arm - hem) / length).min(0.52);
        let span = (bind[J_L_UARM][1] + bind[J_R_UARM][1]) * 0.5 - hem;
        let chest = (bind[J_SPINE2][1] - hem) / span;
        if upper < 0.35 || !(0.30..=0.75).contains(&span) || !(0.65..=0.95).contains(&chest) {
            return None;
        }

        // Compare the centre of the front panel with its two shoulders
        // below the chest pivot. A convex panel needs no extra room.
        let mut depth = [0.; 2];
        let mut weight = [0.; 2];
        for (v, _) in points() {
            let [x, y, z] = v.pos;
            let x = x.abs() / span;
            let h = (y - hem) / span;
            let front = ease((z / span - 0.15) / 0.067);
            let band = ease((h - chest + 0.16) / 0.05)
                * ease((chest - 0.04 - h) / 0.05);
            let center = ease((0.05 - x) / 0.027);
            let side = ease((x - 0.08) / 0.036) * ease((0.19 - x) / 0.042);
            for (i, sample) in [center, side].into_iter().enumerate() {
                let w = front * band * sample;
                depth[i] += z * w;
                weight[i] += w;
            }
        }
        let bridge = if weight[0].min(weight[1]) >= 4. {
            (depth[1] / weight[1] - depth[0] / weight[0]).clamp(0., 0.04 * span)
        } else {
            0.
        };
        Some(Self {
            hem,
            length,
            upper,
            span,
            chest,
            bridge,
        })
    }

    fn offset(&self, p: Vec3) -> Vec3 {
        let y = p.y - self.hem;
        let h = y / self.span;
        let x = p.x.abs() / self.span;
        let front = ease((p.z / self.span - 0.15) / 0.067);
        let center = ease((0.155 - x) / 0.112);
        let rise = ease((h - self.chest + 0.30) / 0.20)
            * ease((self.chest + 0.14 - h) / 0.24);
        let bridge = self.bridge * front * center * rise;

        // Let the sides hang straighter across the waist and leave
        // the armhole free. Retain the measured volume at the front.
        let waist = ease((h - 0.12) / 0.36)
            * ease((self.chest - 0.04 - h) / 0.32)
            * ease((0.48 - x) / 0.08);
        let panel =
            Vec3::new(0.057 * p.x, 0., 0.028 * p.z - 0.007 * self.span) * waist + Vec3::Z * bridge;

        // The original hem clearance protects the waistband through
        // hip flexion. Release it over the lower panel as the two separate.
        let clearance = ease((0.215 - y) / 0.135);
        if clearance == 0. {
            return panel;
        }
        let local = (p - Vec3::Y * self.hem) / self.length;
        let hem = self.length * drape(local, self.upper);
        let adjusted = panel.lerp(hem, clearance);
        // The front edge crosses the shorts in deep hip flexion. Give
        // the overlapping part a slight lift and clearance before the
        // panel turns inward. Preserve the side seams and the back.
        let front = p + adjusted;
        let allowance = ease((0.075 - (front.y - self.hem)) / 0.060)
            * ease((0.145 - front.x.abs()) / 0.070)
            * ease((front.z - 0.105) / 0.028);
        adjusted + Vec3::new(0., 0.002, 0.001) * allowance
    }
}

pub(super) fn fit(mesh: &mut Mesh, bind: &[[f32; 3]]) {
    let Some(panel) = Panel::measure(mesh, bind) else { return };
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for (v, e) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        if !shirt(e) {
            continue;
        }
        let p = Vec3::from(v.pos);
        let offset = panel.offset(p);
        if offset == Vec3::ZERO {
            continue;
        }
        let q = p + offset;
        v.pos = q.to_array();
        lo = lo.min(q);
        hi = hi.max(q);
        let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
            axis + (panel.offset(p + 0.001 * axis) - panel.offset(p - 0.001 * axis)) / 0.002
        });
        transport(v, e, axes);
    }
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
}
