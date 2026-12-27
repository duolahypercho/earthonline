// SPDX-License-Identifier: Apache-2.0
//! Establish an ordered UV and polygon correspondence once, ahead of sampling.
use crate::ribbons::{self, Ribbon};
use anyhow::{Context, Result, ensure};
use eo_agents::dna::{Mesh, Model, Surface};
use glam::{Vec2, Vec3};
use std::collections::BTreeSet;

pub struct Head {
    pub points: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
    pub roles: Vec<[u8; 4]>,
    pub actions: BTreeSet<usize>,
    map: Vec<(usize, Vec<usize>)>,
    strips: Vec<Ribbon>,
}

fn u32le(b: &[u8]) -> usize {
    u32::from_le_bytes(b[..4].try_into().unwrap()) as usize
}

fn match_surface(mesh: &Mesh, ids: &[usize], uvs: &[Vec2], triangles: &[[usize; 3]]) -> Result<()> {
    ensure!(
        ids.len() == mesh.corners.len(),
        "wrong layout count for {} ({} vs {})",
        mesh.name,
        ids.len(),
        mesh.corners.len()
    );
    let mut lookup = vec![None; uvs.len()];
    for (j, (&i, c)) in ids.iter().zip(&mesh.corners).enumerate() {
        let [u, v] = mesh.texcoords[c.uv as usize];
        let err = uvs[i].distance(Vec2::new(u, 1. - v));
        ensure!(
            err <= 3.6e-5,
            "UV correspondence failed on {} at {j} ({err})",
            mesh.name
        );
        lookup[i] = Some(j as u32);
    }
    // Both diagonals are legal. All four corners must come from one source
    // polygon and every triangle must consume a distinct allowed triple.
    let mut choices = BTreeSet::new();
    for &[a, b, c, d] in &mesh.polygons {
        for mut q in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
            q.sort_unstable();
            if q[0] != q[1] && q[1] != q[2] {
                choices.insert(q);
            }
        }
    }
    let mut matched = 0;
    for t in triangles {
        let [a, b, c] = t.map(|i| lookup[i]);
        if let [Some(a), Some(b), Some(c)] = [a, b, c] {
            let mut q = [a, b, c];
            q.sort_unstable();
            ensure!(
                choices.remove(&q),
                "polygon mismatch on {} at {q:?}",
                mesh.name
            );
            matched += 1;
        } else {
            ensure!(
                a.is_none() && b.is_none() && c.is_none(),
                "triangle crosses source part"
            );
        }
    }
    ensure!(
        matched == mesh.triangles.len(),
        "{} triangle coverage {}/{}",
        mesh.name,
        matched,
        mesh.triangles.len()
    );
    Ok(())
}

impl Head {
    pub fn skin_indices(&self) -> &[usize] {
        &self.map[0].1
    }

    pub fn read(b: &[u8], model: &Model) -> Result<Self> {
        ensure!(
            model.level() == 0 && model.rig().definition().axes == [0, 2, 4],
            "need a Y-up source face at LOD0"
        );
        ensure!(
            b.len() >= 16 && b.starts_with(b"EOH2"),
            "expected a measured EOH2 head"
        );
        let n = u32le(&b[4..]);
        let ni = u32le(&b[8..]);
        let nd = u32le(&b[12..]);
        ensure!(
            (3..=1_000_000).contains(&n)
                && (3..=6_000_000).contains(&ni)
                && ni.is_multiple_of(3)
                && nd <= n * 8
                && b.len() == 16 + 52 * n + 4 * ni + 32 * nd,
            "head size"
        );
        let (v, rest) = b[16..].split_at(n * 52);
        let (ix, deltas) = rest.split_at(4 * ni);
        let mut points = Vec::with_capacity(n);
        let mut roles = Vec::with_capacity(n);
        let mut uvs = Vec::with_capacity(n);
        for s in v.chunks_exact(52) {
            let f = |i: usize| f32::from_le_bytes(s[i..i + 4].try_into().unwrap());
            let p = Vec3::new(f(0), f(4), f(8));
            ensure!(
                p.is_finite() && p.abs().max_element() <= 3.,
                "invalid head vertex"
            );
            points.push(p);
            uvs.push(Vec2::new(f(24), f(28)));
            roles.push([s[48], s[49], s[50], s[51]]);
        }
        let actions = deltas.chunks_exact(32).map(|d| u32le(&d[4..])).collect();
        let mut triangles = Vec::with_capacity(ni / 3);
        for t in ix.chunks_exact(12) {
            let ids = [u32le(t), u32le(&t[4..]), u32le(&t[8..])];
            ensure!(ids.iter().all(|&i| i < n), "head index");
            triangles.push(ids);
        }
        let mut map = Vec::new();
        let mut covered = 0;
        for (name, mask) in [
            ("head_lod0_mesh", 0x11),
            ("teeth_lod0_mesh", 0x58),
            ("eyeLeft_lod0_mesh", 0x54),
            ("eyeRight_lod0_mesh", 0x55),
            ("eyeshell_lod0_mesh", 155),
            ("eyeEdge_lod0_mesh", 153),
        ] {
            let (slot, mesh) = model
                .meshes()
                .iter()
                .enumerate()
                .find(|(_, m)| m.name == name)
                .with_context(|| format!("missing source {name}"))?;
            let ids: Vec<_> = roles
                .iter()
                .enumerate()
                .filter(|&(i, a)| match mask {
                    0x54 | 0x55 => {
                        matches!(a[3], 0x54 | 0x55) && (points[i].x > 0.) == (mask == 0x54)
                    }
                    155 | 153 => a[3] == 0x75 && a[0] == mask,
                    _ => a[3] == mask,
                })
                .map(|(i, _)| i)
                .collect();
            match_surface(mesh, &ids, &uvs, &triangles)?;
            covered += ids.len();
            map.push((slot, ids));
        }
        let strips = ribbons::bind(&points, &roles, &triangles)?;
        ensure!(
            covered + strips.len() * 12 == n,
            "unmatched target vertices"
        );
        Ok(Self {
            points,
            triangles,
            roles,
            actions,
            map,
            strips,
        })
    }

    /// Match normals across UV seams only when the original corner stream
    /// shares both position and shading normal. Preserve intentional splits.
    pub fn normal_groups(&self, model: &Model) -> Vec<usize> {
        let mut groups = (0..self.points.len()).collect::<Vec<_>>();
        for (slot, ids) in &self.map {
            let mesh = &model.meshes()[*slot];
            let mut known = std::collections::BTreeMap::new();
            for (&i, c) in ids.iter().zip(&mesh.corners) {
                groups[i] = *known.entry((c.position, c.normal)).or_insert(i);
            }
        }
        groups
    }

    pub fn transfer(&self, model: &Model, rest: &[Surface], pose: &[Surface]) -> Result<Vec<Vec3>> {
        self.offsets(model, |slot, v| {
            pose[slot].positions[v] - rest[slot].positions[v]
        })
    }

    pub fn offsets(
        &self,
        model: &Model,
        change: impl Fn(usize, usize) -> Vec3,
    ) -> Result<Vec<Vec3>> {
        let mut dp = vec![Vec3::ZERO; self.points.len()];
        for (slot, ids) in &self.map {
            let mesh = &model.meshes()[*slot];
            for (&i, corner) in ids.iter().zip(&mesh.corners) {
                let v = corner.position as usize;
                dp[i] = change(*slot, v) * 0.01;
            }
        }
        for strip in &self.strips {
            strip.follow(&self.points, &mut dp)?;
        }
        ensure!(
            dp.iter().all(|v| v.is_finite()),
            "non-finite expression transfer"
        );
        Ok(dp)
    }
}
