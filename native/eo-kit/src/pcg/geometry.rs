use crate::{
    elevation::NON_COLLIDING_KINDS,
    pipeline::{self, Planned, RungMesh},
};
use std::ops::Range;

#[derive(Debug, PartialEq)]
pub struct PartRange {
    pub id: String,
    pub group: usize,
    pub indices: Range<usize>,
    pub collision: bool,
}

/// Positions stay in the original plan frame for the existing kit renderer.
/// Subtract origin exactly once, in f64, for placement by a planetary cell.
/// Index ranges are group-local. The caller owns all GPU material IDs.
pub struct Geometry {
    pub source: String,
    pub key: u64,
    pub origin: [f64; 3],
    pub local_bounds: [[f64; 3]; 2],
    pub revision: [u8; 32],
    pub mesh: RungMesh,
    pub parts: Vec<PartRange>,
}

impl Geometry {
    /// Metre UV0 for an indexed triangle, with seams at changes of dominant
    /// axis. Emit per corner when exporting. Orient the basis so U cross V
    /// points along the shading normal (+Y normal maps, positive handedness).
    /// The kit shader itself keeps its world projection and packed palette.
    pub fn uv0(&self, group: usize, triangle: usize) -> Option<[[f64; 2]; 3]> {
        let sink = &self.mesh.groups.get(group)?.2;
        let indices = sink.indices.chunks_exact(3).nth(triangle)?;
        let [a, b, c] = [0, 1, 2].map(|i| sink.positions[indices[i] as usize]);
        let n = sink.normals[indices[0] as usize];
        let cross = [0, 1, 2].map(|i| {
            let (u, v) = ((i + 1) % 3, (i + 2) % 3);
            (b[u] - a[u]) * (c[v] - a[v]) - (c[u] - a[u]) * (b[v] - a[v])
        });
        let axis = (0..3).max_by(|&i, &j| cross[i].abs().total_cmp(&cross[j].abs()))?;
        if cross[axis].abs() <= 1e-12 {
            return None;
        }
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        Some([a, b, c].map(|p| {
            [
                p[u] - self.origin[u],
                (p[v] - self.origin[v]) * f64::from(n[axis].signum()),
            ]
        }))
    }

    pub fn collision(&self) -> impl Iterator<Item = [[f64; 3]; 3]> + '_ {
        self.parts
            .iter()
            .filter(|p| p.collision)
            .flat_map(move |p| {
                let sink = &self.mesh.groups[p.group].2;
                sink.indices[p.indices.clone()]
                    .chunks_exact(3)
                    .map(move |tri| {
                        std::array::from_fn(|i| {
                            let v = sink.positions[tri[i] as usize];
                            std::array::from_fn(|k| v[k] - self.origin[k])
                        })
                    })
            })
    }
}

/// A static building resource. Exclude dynamic door leaves, sign lettering,
/// fabric awnings and glass from collision by part, not by whole material.
pub fn cook(source: &str, key: u64, planned: &Planned) -> Result<Geometry, &'static str> {
    let meta = planned.plan.extra.get("pcg").ok_or("missing source")?;
    if meta["source"] != source || meta["key"] != key {
        return Err("source mismatch");
    }
    let mut parts = vec![];
    let mesh = pipeline::emit_rung(planned, 0, 0, &|_| false, |part, group, indices| {
        if !indices.is_empty() {
            parts.push(PartRange {
                id: part.id.clone(),
                group,
                indices,
                collision: !NON_COLLIDING_KINDS.contains(&part.kind.as_str()),
            });
        }
    })
    .0;
    let center = planned.frame.centroid;
    let origin = [
        center.x,
        planned.plan.base_y - meta["minimumHeight"].as_f64().ok_or("minimum height")?,
        center.z,
    ];
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut bytes = serde_json::to_vec(&(crate::KIT_SOURCE_HASH, meta, &planned.spec))
        .map_err(|_| "invalid rule")?;
    for (name, paint, sink) in &mesh.groups {
        let name_base = pipeline::base_material_name(name);
        if !crate::kit_material_kinds().contains_key(name_base) {
            return Err("unknown finish");
        }
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&paint.unwrap_or(u32::MAX).to_le_bytes());
        bytes.extend_from_slice(&(sink.positions.len() as u64).to_le_bytes());
        for (v, n) in sink.positions.iter().zip(&sink.normals) {
            if (n.iter().map(|x| x * x).sum::<f32>() - 1.).abs() > 1e-4
                || !n.iter().all(|x| x.is_finite())
            {
                return Err("invalid normal");
            }
            for i in 0..3 {
                let local = v[i] - origin[i];
                if !local.is_finite() {
                    return Err("invalid position");
                }
                lo[i] = lo[i].min(local);
                hi[i] = hi[i].max(local);
                bytes.extend_from_slice(&local.to_le_bytes());
                bytes.extend_from_slice(&n[i].to_le_bytes());
            }
        }
        bytes.extend_from_slice(&(sink.indices.len() as u64).to_le_bytes());
        for i in &sink.indices {
            bytes.extend_from_slice(&i.to_le_bytes());
        }
    }
    if parts.is_empty() {
        return Err("empty building");
    }
    for p in &mut parts {
        p.collision &=
            pipeline::kit_spec_is_glass(pipeline::base_material_name(&mesh.groups[p.group].0))
                != Some(true);
        bytes.extend_from_slice(p.id.as_bytes());
        bytes.push(u8::from(p.collision));
        for n in [p.group, p.indices.start, p.indices.end] {
            bytes.extend_from_slice(&(n as u64).to_le_bytes());
        }
    }
    Ok(Geometry {
        source: source.into(),
        key,
        origin,
        local_bounds: [lo, hi],
        revision: eo_data::tables::sha256(&bytes),
        mesh,
        parts,
    })
}
