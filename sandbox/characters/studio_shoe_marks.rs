// SPDX-License-Identifier: Apache-2.0
//! Opt-in shoe chart for one freshly loaded fitted actor, before GPU upload.
//! Only UV0 and the low material ID change. In particular HD UV retains the
//! original ankle-relative coordinates used by the portrait shoe shader.
use super::anchors::Anchor;
use anyhow::{Context, Result, ensure};
use eo_agents::{
    AgentMaterial, M_ATLAS, M_HERO_HEAD, M_PERSON_ROLE_MASK, M_PERSON_ROLE_SHIFT, M_ROLE_CLOTH,
    library::Library, people::Atlas, vertex_role,
};
use glam::{Vec2, Vec3, Vec3Swizzles};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const N: usize = 256;
const R: f32 = 0.0155;
const CLOTH: u32 = M_ROLE_CLOTH << M_PERSON_ROLE_SHIFT;
const PERIOD: usize = 240;
const PAD: usize = (N - PERIOD) / 2;
const NAMES: [[&str; 3]; 2] = [["LANK", "LHEE", "LTOE"], ["RANK", "RHEE", "RTOE"]];
// Each foot has its own 240x64 leather chart. The lower strips hold a
// common metric projection for the laces and another for the heel trim.
const LACE: Vec2 = Vec2::new(128., 167.);
const TRIM: Vec2 = Vec2::new(128., 221.);
const PX_M: f32 = 450.;

fn pixel(uv: [u16; 2]) -> Vec2 {
    Vec2::from(uv.map(f32::from)) * (N as f32 / 65535.)
}

fn pack(p: Vec2) -> [u16; 2] {
    p.to_array()
        .map(|v| (v * (65535. / N as f32)).round() as u16)
}

fn upper_uv(uv: [u16; 2], side: usize) -> Vec2 {
    // The original leather chart spans [0.51,0.99] x [0.26,0.49].
    // Round to its 28 horizontal and six vertical intervals to remove
    // unorm error at shared edges, including the two copies of the seam.
    let f = Vec2::from(uv.map(f32::from)) / 65535.;
    let grid = Vec2::new(28., 6.);
    let q = ((f - Vec2::new(0.51, 0.26)) / Vec2::new(0.48, 0.23) * grid).round() / grid;
    Vec2::new(PAD as f32, 5. + 73. * side as f32) + q * Vec2::new(PERIOD as f32, 64.)
}

// Shared projected footprints continue over the leather, piping and laces.
// Depth gates exclude the sole under the toe and the far side of the shoe.
fn inside(p: Vec3, [ankle, heel, toe]: [Vec3; 3]) -> bool {
    let a = p - ankle;
    let h = p - heel;
    let t = p - toe;
    (a.x.abs() < 0.022 && a.yz().length_squared() <= R * R)
        || (h.z.abs() < 0.022 && h.xy().length_squared() <= R * R)
        || (t.y.abs() < 0.026 && t.xz().length_squared() <= R * R)
}

// These two islands are disconnected from the leather and from each other.
// Keep the lace chart below V=0.75, where native forced rubber would tint it.
fn detail(p: Vec3, [_, heel, toe]: [Vec3; 3], lace: bool) -> Vec2 {
    if lace {
        let d = p - toe;
        return LACE + Vec2::new(d.z, d.x.clamp(-0.040, 0.040)) * PX_M;
    }
    let d = p - heel;
    // Advance the rest of the outsole into the black margin. Projecting
    // straight through the heel would otherwise paint the front bumper.
    let below = -d.y + (d.z - 0.022).max(0.);
    TRIM + Vec2::new(d.x, below.clamp(-0.050, 0.055)) * PX_M
}

// Four samples per texel. OR coverage along shared edges so triangle order
// and winding cannot open a crack in the white part of a disc.
fn stamp(mask: &mut [u8], [a, b, c]: [Vec2; 3], [p, q, r]: [Vec3; 3], centres: [Vec3; 3]) {
    let lo = a.min(b).min(c).floor().as_uvec2();
    let hi = a.max(b).max(c).ceil().as_uvec2();
    let det = (b - a).perp_dot(c - a);
    if det.abs() < 1e-5 {
        return;
    }
    for y in lo.y..hi.y {
        for x in lo.x..hi.x {
            for i in 0..4 {
                let s = Vec2::new(
                    x as f32 + 0.25 + (i & 1) as f32 * 0.5,
                    y as f32 + 0.25 + (i >> 1) as f32 * 0.5,
                );
                let v = (s - a).perp_dot(c - a) / det;
                let w = (b - a).perp_dot(s - a) / det;
                if v.min(w).min(1. - v - w) >= -1e-5
                    && inside(p + v * (q - p) + w * (r - p), centres)
                {
                    mask[y as usize * N + x as usize] |= 1 << i;
                }
            }
        }
    }
}

fn atlas(mut mask: Vec<u8>) -> Atlas {
    // Wrap both vertical edges of each leather chart into a mip gutter.
    for row in mask.chunks_exact_mut(N).take(145) {
        row.copy_within(PERIOD..PERIOD + PAD, 0);
        row.copy_within(PAD..2 * PAD, N - PAD);
    }
    let mut color = Vec::with_capacity(N * N * 4);
    for (i, bits) in mask.into_iter().enumerate() {
        let p = Vec2::new((i % N) as f32 + 0.5, (i / N) as f32 + 0.5);
        let d = p.distance(LACE).min(p.distance(TRIM));
        let alpha = (bits.count_ones() as f32 * 0.25).max((R * PX_M + 0.5 - d).clamp(0., 1.));
        for base in [41., 44., 48.] {
            color.push((base + (253. - base) * alpha).round() as u8);
        }
        color.push(255);
    }
    Atlas {
        res: N as u32,
        maps: [
            color,
            [128, 128, 255, 255].repeat(N * N),
            [255, 193, 0, 255].repeat(N * N),
        ],
        ..Default::default()
    }
}

struct Plan {
    edits: BTreeMap<usize, [u16; 2]>,
    samples: Vec<(&'static str, Vec2)>,
    receipt: Value,
}

fn plan(lib: &Library, id: u32, anchors: &[Anchor], mask: &mut [u8]) -> Result<Plan> {
    let m = lib.meshes.get(id as usize).context("missing shoe mesh")?;
    let base = usize::try_from(m.base_vertex)?;
    let first = m.first_index as usize;
    let indices = lib
        .indices
        .get(first..first + m.index_count as usize)
        .context("shoe indices")?;
    let n = *indices.iter().max().context("empty shoe mesh")? as usize + 1;
    let vs = lib
        .vertices
        .get(base..base + n)
        .context("missing shoe vertices")?;
    let ex = lib
        .hero_extra
        .get(base..base + n)
        .context("missing shoe attributes")?;
    ensure!(
        indices.len() % 3 == 0
            && !lib
                .meshes
                .iter()
                .any(|other| other.base_vertex > m.base_vertex
                    && (other.base_vertex as usize) < base + n),
        "invalid shoe mesh extent"
    );
    let shoe = |i: usize| matches!(ex[i].attrs, [149, _, _, 9]);
    let mut faces = [Vec::new(), Vec::new()];
    for tri in indices.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]].map(|i| i as usize);
        if !ids.iter().copied().any(shoe) {
            continue;
        }
        let side = usize::from(vs[ids[0]].pos[0] < 0.);
        for i in ids {
            let v = &vs[i];
            let mat = lib
                .materials
                .get((v.tag & 65535) as usize)
                .context("shoe material")?;
            ensure!(
                shoe(i)
                    && vertex_role(v.tag) == M_ROLE_CLOTH
                    && ex[i].morph_vertex == u32::MAX
                    && usize::from(v.pos[0] < 0.) == side
                    && Vec3::from(v.pos).is_finite()
                    && mat.flags & (M_ATLAS | M_PERSON_ROLE_MASK) == (M_ATLAS | CLOTH),
                "mixed or unsupported shoe triangle"
            );
        }
        faces[side].push(ids);
    }
    let mut edits = BTreeMap::new();
    let mut samples = Vec::new();
    let mut counts = [0usize; 3];
    for (side, tris) in faces.iter().enumerate() {
        let find = |name: &'static str| {
            anchors
                .iter()
                .find(|a| a.name == name)
                .with_context(|| format!("missing shoe landmark {name}"))
        };
        let [a, h, t] = NAMES[side].map(find);
        let marks = [a?, h?, t?];
        for mark in marks {
            let ids = mark.indices.map(|i| i as usize);
            ensure!(tris.contains(&ids), "{} is off the fitted shoe", mark.name);
            let rest = ids
                .into_iter()
                .zip(mark.bary)
                .map(|(i, w)| Vec3::from(vs[i].pos) * w)
                .sum::<Vec3>();
            ensure!(
                rest.distance(mark.rest) < 1e-5,
                "stale {} attachment",
                mark.name
            );
        }
        let centres = marks.map(|a| a.rest);
        // The narrow welt reuses the original leather UVs. Resolve its
        // separate connected component before placing any atlas samples.
        let mut leather: BTreeSet<_> = marks[0].indices.map(|i| i as usize).into_iter().collect();
        loop {
            let before = leather.len();
            for &tri in tris {
                if tri.iter().any(|i| leather.contains(i)) {
                    leather.extend(tri);
                }
            }
            if leather.len() == before {
                break;
            }
        }
        ensure!(
            leather.contains(&(marks[1].indices[0] as usize)),
            "heel and ankle charts differ"
        );
        for &tri in tris {
            let points = tri.map(|i| Vec3::from(vs[i].pos));
            let upper = leather.contains(&tri[0]);
            let lace = !upper && points.iter().all(|p| p.y > 0.045);
            let uvs = tri.map(|i| {
                if upper {
                    upper_uv(vs[i].uv, side)
                } else {
                    detail(Vec3::from(vs[i].pos), centres, lace)
                }
            });
            for (i, uv) in tri.into_iter().zip(uvs) {
                ensure!(
                    uv.is_finite()
                        && uv.min_element() >= 0.
                        && uv.max_element() < N as f32
                        && (!upper
                            || ((7.9..=248.1).contains(&uv.x)
                                && (4.9..=69.1).contains(&(uv.y - 73. * side as f32))))
                        && (upper || lace || vs[i].pos[1] < 0.052),
                    "shoe chart out of bounds"
                );
                let packed = pack(uv);
                ensure!(
                    edits
                        .insert(base + i, packed)
                        .is_none_or(|prev| prev == packed),
                    "inconsistent shoe UV at shared corner"
                );
            }
            counts[if upper {
                0
            } else if lace {
                1
            } else {
                2
            }] += 1;
            if upper {
                ensure!(
                    (uvs[0].max(uvs[1]).max(uvs[2]) - uvs[0].min(uvs[1]).min(uvs[2])).x < 20.,
                    "triangle bridges leather seam"
                );
                stamp(mask, uvs, points, centres);
            }
        }
        for mark in marks {
            let uv = mark
                .indices
                .into_iter()
                .zip(mark.bary)
                .map(|(i, w)| pixel(edits[&(base + i as usize)]) * w)
                .sum::<Vec2>();
            samples.push((mark.name, uv));
        }
    }
    let receipt = json!({"mesh_id":id,"base_vertex":base,"changed_vertices":edits.len(),
        "upper_faces":counts[0],"lace_faces":counts[1],"trim_and_sole_faces":counts[2]});
    Ok(Plan {
        edits,
        samples,
        receipt,
    })
}

pub(crate) fn paint(
    lib: &mut Library,
    model: u32,
    full: &[Anchor],
    reduced: &[Anchor],
) -> Result<Value> {
    let actor = lib
        .models
        .get(model as usize)
        .context("missing shoe actor")?;
    let cast = lib
        .meta
        .metahuman_actor
        .as_ref()
        .context("missing fitted shoe cast")?;
    let near = cast
        .portrait_mesh_for(model)
        .context("missing live shoe tier")?;
    let layer = i32::try_from(lib.atlases.len())?;
    let material = u16::try_from(lib.materials.len())?;
    ensure!(
        cast.actor_bind(model).is_some()
            && lib.meta.atlas_res == N as u32
            && lib
                .atlases
                .iter()
                .all(|a| a.res == N as u32 && a.bc_levels == 0),
        "expected fitted actor with ordinary 256px atlas"
    );
    let mut mask = vec![0; N * N];
    let a = plan(lib, actor.meshes[0], full, &mut mask)?;
    let b = plan(lib, near, reduced, &mut mask)?;
    ensure!(
        a.edits.keys().all(|k| !b.edits.contains_key(k)),
        "aliased shoe tiers"
    );
    let page = atlas(mask);
    for &(name, uv) in a.samples.iter().chain(&b.samples) {
        let index = uv.y as usize * N + uv.x as usize;
        ensure!(
            page.maps[0][4 * index] > 200,
            "unpainted shoe centre {name}"
        );
    }
    // Both tiers must validate before any change becomes visible.
    lib.atlases.push(page);
    lib.materials.push(AgentMaterial {
        base: [1.; 4],
        params: [1., 0., 1., 0.],
        layer,
        flags: CLOTH | M_ATLAS | M_HERO_HEAD,
        ..Default::default()
    });
    for (index, uv) in a.edits.into_iter().chain(b.edits) {
        let v = &mut lib.vertices[index];
        v.uv = uv;
        v.tag = (v.tag & !65535) | u32::from(material);
    }
    Ok(
        json!({"markers":NAMES,"diameter_mm":31,"atlas_layer":layer,"material":material,
        "lod0":a.receipt,"lod1":b.receipt,"centres_checked":12}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_leather_chart_maps_to_exact_period() {
        let left = upper_uv([33407, 17024], 0);
        let right = upper_uv([64895, 17024], 0);
        assert_eq!(left, Vec2::new(8., 5.));
        assert_eq!(right - left, Vec2::new(PERIOD as f32, 0.));
    }

    #[test]
    fn near_side_only_and_laces_share_toe_projection() {
        let marks = [Vec3::X, Vec3::ZERO, Vec3::Z];
        assert!(inside(Vec3::Y * 0.015, marks));
        assert!(!inside(Vec3::Y * 0.016, marks));
        assert!(!inside(Vec3::Z * 0.1, marks));
        assert!(detail(Vec3::Z * 0.1, marks, false).distance(TRIM) > R * PX_M);
        assert_eq!(detail(Vec3::Z + Vec3::Y * 0.004, marks, true), LACE);
    }

    #[test]
    fn two_sided_seam_padding_and_opaque_fill() {
        let mut mask = vec![0; N * N];
        mask[PAD] = 15;
        mask[N - PAD - 1] = 15;
        let page = atlas(mask);
        for x in [PAD - 1, PAD, N - PAD - 1, N - PAD] {
            assert_eq!(page.maps[0][4 * x], 253);
        }
        assert!(page.maps[0].chunks_exact(4).all(|p| p[3] == 255));
    }
}
