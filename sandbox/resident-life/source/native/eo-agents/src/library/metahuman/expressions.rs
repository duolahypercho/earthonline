//! Optional extension of the five-control crowd head using the face chart
//! of a measured resident in the same authenticated collection. Correspondence
//! is exact in the packed chart. Never average across a lip or an eyelid.
use super::*;
use crate::HeroMorphDelta;
use crate::morphs::*;
use std::collections::BTreeSet;

const ORIGINAL: [usize; 5] = [
    AK_EYE_BLINK_L,
    AK_EYE_BLINK_R,
    AK_JAW_OPEN,
    AK_MOUTH_SMILE_L,
    AK_MOUTH_SMILE_R,
];
const SUPPLEMENT: [usize; 12] = [
    AK_BROW_OUTER_UP_L,
    AK_BROW_OUTER_UP_R,
    AK_CHEEK_SQUINT_L,
    AK_CHEEK_SQUINT_R,
    AK_EYE_SQUINT_L,
    AK_EYE_SQUINT_R,
    AK_MOUTH_DIMPLE_L,
    AK_MOUTH_DIMPLE_R,
    AK_MOUTH_LOWER_DOWN_L,
    AK_MOUTH_LOWER_DOWN_R,
    AK_MOUTH_UPPER_UP_L,
    AK_MOUTH_UPPER_UP_R,
];

fn applicable(key: u16) -> bool {
    if key < 0x8000 {
        return SUPPLEMENT.contains(&usize::from(key));
    }
    // Existing controls retain their original response (including half
    // samples). Only include residuals involving a new control.
    let a = usize::from((key >> 8) & 0x7f);
    let b = usize::from(key & 0xff);
    is_corrective(key.into()) && (SUPPLEMENT.contains(&a) || SUPPLEMENT.contains(&b))
}

struct Point {
    position: Vec3,
    extra: Vec<HeroMorphDelta>,
}

pub(super) struct Donor {
    chart: BTreeMap<[u16; 2], Point>,
    active: usize,
}

impl Donor {
    pub(super) fn new(root: &Path, expected: &str) -> Result<Self> {
        // Body fitting translates the head and refits its neck. Compare
        // both faces in the authored chart frame before those operations.
        // The expression displacements themselves are translation invariant.
        let manifest = read_limited(&root.join("cast.json"), 256 << 10)?;
        ensure!(hex_digest(&manifest) == expected, "expression source changed");
        let cast: Cast = serde_json::from_slice(&manifest)?;
        let [actor] = cast.actors.as_slice() else { anyhow::bail!("expected a single source") };
        let bytes = actor.read(&root.join("1"), "head.eom", 128 << 20)?;
        let mesh = decode_mesh(&bytes, true)?;
        let mut chart = BTreeMap::new();
        let mut controls = BTreeSet::new();
        let mut active = 0;
        for (vi, row) in mesh.extra.iter().enumerate() {
            if row.attrs[3] != 0x11 {
                continue;
            }
            let mut extra = Vec::new();
            if row.morph_vertex != u32::MAX {
                let h = mesh.morphs.headers[row.morph_vertex as usize];
                let start = h.delta_offset as usize;
                for &d in &mesh.morphs.deltas[start..start + h.delta_count as usize] {
                    let key = d.shape_and_dx as u16;
                    if applicable(key) {
                        extra.push(d);
                        controls.insert(usize::from(key));
                    }
                }
            }
            active += extra.len();
            let point = Point {
                position: Vec3::from(mesh.tier.vertices[vi].pos),
                extra,
            };
            ensure!(
                chart.insert(row.hd_uv, point).is_none(),
                "ambiguous expression chart"
            );
        }
        ensure!(
            SUPPLEMENT.iter().all(|key| controls.contains(key)),
            "incomplete expression source"
        );
        Ok(Self { chart, active })
    }

    pub(super) fn extend(&self, mesh: &mut Mesh) -> Result<()> {
        let mut rows = Vec::with_capacity(mesh.extra.len());
        let mut existing = BTreeSet::new();
        let mut copied = 0;
        let mut seen = BTreeSet::new();
        for (i, vertex) in mesh.extra.iter().enumerate() {
            let mut deltas = if vertex.morph_vertex == u32::MAX {
                Vec::new()
            } else {
                let h = mesh.morphs.headers[vertex.morph_vertex as usize];
                let start = h.delta_offset as usize;
                mesh.morphs.deltas[start..start + h.delta_count as usize].to_vec()
            };
            if vertex.attrs[3] == 0x11 {
                let d = self
                    .chart
                    .get(&vertex.hd_uv)
                    .context("unmatched expression chart")?;
                let p = Vec3::from(mesh.tier.vertices[i].pos);
                // Reject a different origin, unit system or incompatible
                // anatomy even when texture coordinates happen to match.
                ensure!(
                    d.position.distance(p) <= 0.015,
                    "incompatible expression rest position"
                );
                ensure!(seen.insert(vertex.hd_uv), "ambiguous recipient expression chart");
                existing.extend(deltas.iter().map(|x| x.shape_and_dx as u16 as usize));
                copied += d.extra.len();
                deltas.extend_from_slice(&d.extra);
                ensure!(deltas.len() <= 16, "expression extension exceeds vertex budget");
            }
            rows.push(deltas);
        }
        ensure!(
            existing == BTreeSet::from(ORIGINAL),
            "expected the five-control face"
        );
        ensure!(
            copied == self.active,
            "recipient omits animated regions of the source chart"
        );
        mesh.morphs = finalize_morphs(rows);
        for (extra, &header) in mesh.extra.iter_mut().zip(&mesh.morphs.vertex_header) {
            extra.morph_vertex = header;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metahuman_mixed_expression_extension_leaves_existing_curves_alone() {
        for key in ORIGINAL {
            assert!(!applicable(key as u16));
        }
        for key in SUPPLEMENT {
            assert!(applicable(key as u16));
        }
        assert!(!applicable(0x9717));
        assert!(!applicable(0x9818));
        assert!(!applicable(0xa73a));
        assert!(!applicable(0xba3a));
        assert!(applicable(0xa730));
        assert!(applicable(0xb03a));
        assert!(applicable(0xb030));
        assert!(!applicable(0xb027));
    }
}
