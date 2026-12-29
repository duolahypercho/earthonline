// SPDX-License-Identifier: Apache-2.0
//! The source face is one continuous shader surface. Recover the anatomical
//! lip role on that surface for the ordinary mesh, leaving the HD material,
//! measured roughness, UVs, morphs and topology intact.
//!
//! In the registered chart two regular edge loops delimit the union of
//! the upper and lower lip regions. Trace the source quads at load time.
//! No masks, landmark tables or editor assets are required at runtime.

use super::{Mesh, atlas_transfer::SOURCE_DNA, hex_digest};
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};

const CORNERS: usize = 1940;
// Sorted UNORM16 UV pairs, independently matched to the named lip regions.
// The reduced resident chart removes corners outside both loops.
const REGION: &str = "f93b0c7c079b4f5790474e0a4a0c5f6997f7fb102714fe9d92ed197cdefc8752";
type Fan = HashMap<u32, Vec<[u32; 2]>>;

fn ring(fans: &Fan, start: u32, first: u32, count: usize, seen: &mut HashSet<u32>) -> Result<()> {
    let (mut previous, mut current) = (start, first);
    for _ in 0..count {
        ensure!(seen.insert(current), "overlapping lip boundaries");
        let edges = fans.get(&current).context("open lip boundary")?;
        ensure!(edges.len() == 4, "irregular lip boundary");
        // Walk two faces around a valence-four vertex to find the
        // continuation of the incoming edge, skipping the quad diagonal.
        let turn = |x| {
            edges
                .iter()
                .find(|e| e[0] == x)
                .map(|e| e[1])
                .context("inconsistent lip boundary winding")
        };
        (previous, current) = (current, turn(turn(previous)?)?);
    }
    ensure!(
        (previous, current) == (start, first),
        "incorrect lip loop length"
    );
    Ok(())
}

pub(super) fn identify(mesh: &Mesh, dna: &str) -> Result<Vec<u32>> {
    if dna != SOURCE_DNA {
        return Ok(Vec::new());
    }
    let face = |i: u32| &mesh.extra[i as usize];
    let midline = |y| {
        mesh.extra
            .iter()
            .position(|e| e.attrs[3] == 0x11 && e.hd_uv == [32768, y])
            .map(|i| i as u32)
            .context("missing reference lip landmark")
    };
    // Three centreline points on the upper lip: the outside margin,
    // the inner margin and the closed-mouth contact row.
    let outer = midline(36143)?;
    let inner = midline(38040)?;
    let contact = midline(37654)?;
    let mut fans = Fan::new();
    let tris = mesh.tier.indices.chunks_exact(3);
    // Some resident heads omit entire triangles elsewhere. A pair of
    // consecutive triangles is a quad only when it shares this diagonal.
    for (lhs, rhs) in tris.clone().zip(tris.skip(1)) {
        if lhs[0] != rhs[0] || lhs[2] != rhs[1] {
            continue;
        }
        let cell = [lhs[0], lhs[1], lhs[2], rhs[2]];
        // Bound work to the surrounding chart tile. Topology determines
        // membership, including at the corners and the inner mouth.
        if !cell.iter().all(|&i| {
            let e = face(i);
            let [u, v] = e.hd_uv;
            e.attrs[3] == 0x11 && (26000..40000).contains(&u) && (34000..43000).contains(&v)
        }) {
            continue;
        }
        for j in 0..4 {
            fans.entry(cell[j])
                .or_default()
                .push([cell[(j + 3) % 4], cell[(j + 1) % 4]]);
        }
    }
    let mut seen = HashSet::with_capacity(CORNERS);
    for (start, count) in [(outer, 112), (inner, 168)] {
        let first = fans
            .get(&start)
            .context("missing lip boundary")?
            .iter()
            .map(|e| e[0])
            .max_by_key(|&i| face(i).hd_uv[0])
            .context("empty lip fan")?;
        ring(&fans, start, first, count, &mut seen)?;
    }
    let mut stack = vec![contact];
    while let Some(i) = stack.pop() {
        if seen.insert(i) {
            ensure!(seen.len() <= CORNERS, "lip region escaped its boundary");
            let edges = fans.get(&i).context("hole in lip region")?;
            stack.extend(edges.iter().map(|e| e[0]));
        }
    }
    ensure!(seen.len() == CORNERS, "incomplete lip region");
    let mut ids: Vec<_> = seen.into_iter().collect();
    ids.sort_unstable_by_key(|&i| face(i).hd_uv);
    let mut bytes = Vec::with_capacity(CORNERS * 4);
    for &i in &ids {
        for value in face(i).hd_uv {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    ensure!(hex_digest(&bytes) == REGION, "lip chart mismatch");
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registered_lip_region_is_complete_and_source_bound() {
        let actor = eo_data::external::METAHUMAN_ACTOR;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let Some(root) = actor.installed(std::env::var_os(actor.env), Some(&repo)) else {
            // A clean install has no registered face. A missing chart must never
            // produce a lip selection, even with the registered DNA identifier.
            let mesh = Mesh { tier: Default::default(), extra: vec![], morphs: Default::default() };
            assert!(identify(&mesh, "different topology").unwrap().is_empty());
            assert!(identify(&mesh, SOURCE_DNA).is_err());
            eprintln!("no optional actor pack installed, verified the missing chart");
            return;
        };
        let bytes = std::fs::read(root.join("1/head.eom")).unwrap();
        let mut mesh = super::super::decode_mesh(&bytes, bytes.starts_with(b"EOH2")).unwrap();
        let ids = identify(&mesh, SOURCE_DNA).unwrap();
        assert_eq!(ids.len(), CORNERS);
        assert!(ids.iter().all(|&i| {
            let v = mesh.tier.vertices[i as usize];
            crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN
                && mesh.extra[i as usize].attrs[3] == 0x11
        }));
        assert!(identify(&mesh, "different topology").unwrap().is_empty());
        // Reordering a quad or damaging an interior UV must not silently
        // select the cheek or the back of the oral cavity.
        let contact = ids
            .iter()
            .copied()
            .find(|&i| mesh.extra[i as usize].hd_uv == [32768, 37654])
            .unwrap();
        let neighbour = ids[ids.len() / 3] as usize;
        let original = mesh.extra[neighbour].hd_uv;
        mesh.extra[neighbour].hd_uv[0] ^= 1;
        assert!(identify(&mesh, SOURCE_DNA).is_err());
        mesh.extra[neighbour].hd_uv = original;
        mesh.tier.indices = mesh
            .tier
            .indices
            .chunks_exact(3)
            .filter(|tri| !tri.contains(&contact))
            .flatten()
            .copied()
            .collect();
        assert!(identify(&mesh, SOURCE_DNA).is_err());
    }
}
