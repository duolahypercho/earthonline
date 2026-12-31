// SPDX-License-Identifier: Apache-2.0
//! Compare facial motion before joint skinning at a live detail change.
//! Keep one source sample per corner layout so an island seam cannot hide
//! missing motion on one of its sides.
use anyhow::{Context, Result, ensure};
use eo_agents::{library::Library, morphs::unpack_morph_delta};
use glam::{Vec2, Vec3};
use serde_json::{Value, json};
use std::collections::BTreeSet;

const SIDE: usize = 96;
const CASES: [&str; 6] = [
    "half_blink",
    "blink",
    "jaw",
    "open_smile",
    "smile",
    "round_vowel",
];
const N: usize = CASES.len();

type Weights = [f32; eo_agents::HERO_MORPH_WEIGHTS];

fn poses() -> [Weights; N] {
    use eo_agents::morphs::{
        AK_EYE_BLINK_L, AK_EYE_BLINK_R, AK_JAW_OPEN, AK_MOUTH_FUNNEL, AK_MOUTH_PUCKER,
        AK_MOUTH_SMILE_L, AK_MOUTH_SMILE_R, FacialController, FacialInput, SpeechVisemeInput, VI_O,
    };
    let mut cases = [[0.; eo_agents::HERO_MORPH_WEIGHTS]; N];
    for lid in [AK_EYE_BLINK_L, AK_EYE_BLINK_R] {
        cases[0][lid] = 0.5;
        cases[1][lid] = 1.;
    }
    cases[2][AK_JAW_OPEN] = 1.;
    cases[3][AK_JAW_OPEN] = 0.45;
    cases[3][AK_MOUTH_SMILE_L] = 0.85;
    cases[3][AK_MOUTH_SMILE_R] = 0.85;
    cases[4][AK_MOUTH_SMILE_L] = 1.;
    cases[4][AK_MOUTH_SMILE_R] = 1.;

    // A portrait can have only the jaw and lip actions for this vowel.
    // Use the controller's onset weights. Exclude unrelated gaze and brow activity.
    let mut speech = SpeechVisemeInput {
        visemes: [0.; 15],
        is_speaking: true,
        vocal_energy: 0.9,
        ..Default::default()
    };
    speech.visemes[VI_O] = 1.;
    let active = FacialController::default().step(&FacialInput {
        speech_viseme: Some(speech),
        ..Default::default()
    });
    for k in [VI_O, AK_JAW_OPEN, AK_MOUTH_FUNNEL, AK_MOUTH_PUCKER] {
        cases[5][k] = active.weights[k];
    }
    cases
}

fn strength(weights: &Weights, key: u16) -> f32 {
    let raw = |i: u16| weights[usize::from(i)];
    if key & 0x8000 == 0 {
        return raw(key);
    }
    let (a, b) = ((key >> 8) & 127, key & 255);
    if a == b {
        4. * raw(a) * (1. - raw(a))
    } else {
        raw(a) * raw(b)
    }
}

#[derive(Clone, Copy)]
struct Point {
    pos: Vec3,
    uv: Vec2,
    motions: [Vec3; N],
}

fn sample(lib: &Library, index: usize, actions: &[Weights; N]) -> Result<Point> {
    let attr = lib.hero_extra[index];
    let mut motions = [Vec3::ZERO; N];
    if attr.morph_vertex != u32::MAX {
        let hdr = lib
            .morph_headers
            .get(attr.morph_vertex as usize)
            .context("missing facial record")?;
        let i = hdr.delta_offset as usize;
        let rows = lib
            .morph_deltas
            .get(i..i + hdr.delta_count as usize)
            .context("missing facial deltas")?;
        for row in rows {
            let (key, d, _) = unpack_morph_delta(*row);
            ensure!(d.is_finite(), "non-finite expression offset");
            for (case, m) in motions.iter_mut().enumerate() {
                *m += strength(&actions[case], key) * d;
            }
        }
    }
    Ok(Point {
        pos: Vec3::from(lib.vertices[index].pos),
        uv: Vec2::from(attr.hd_uv.map(f32::from)) / 65535.,
        motions,
    })
}

fn barycentric(p: Vec2, [a, b, c]: [Vec2; 3]) -> Option<Vec3> {
    let d = (b - a).perp_dot(c - a);
    if d.abs() < 1e-12 {
        return None;
    }
    let v = (p - a).perp_dot(c - a) / d;
    let w = (b - a).perp_dot(p - a) / d;
    let weights = Vec3::new(1. - v - w, v, w);
    (weights.min_element() >= -1e-4).then_some(weights)
}

fn cell(uv: Vec2) -> [usize; 2] {
    uv.to_array()
        .map(|x| ((x * SIDE as f32) as usize).min(SIDE - 1))
}

fn summary(mut mm: Vec<f32>) -> Value {
    mm.sort_unstable_by(f32::total_cmp);
    if mm.is_empty() {
        return Value::Null;
    }
    let q = |n| mm[(mm.len() - 1) * n / 100usize];
    json!({"samples":mm.len(),"median_mm":q(50),"p95_mm":q(95),"p99_mm":q(99),"max_mm":q(100)})
}

/// Resolve a chart-space mismatch into movement along the original
/// surface normal and displacement in its tangent plane. The latter can
/// distort the skin chart even when the silhouette stays still.
fn surface_error(normal: [i8; 4], gap: Vec3) -> Result<(f32, f32)> {
    let [x, y, z, _] = normal;
    let n = Vec3::new(x as f32, y as f32, z as f32)
        .try_normalize()
        .context("missing full skin normal")?;
    let offset = gap.dot(n);
    Ok((1000. * offset, 1000. * (gap - n * offset).length()))
}

#[derive(Clone, Copy)]
struct Witness {
    vertex: usize,
    uv: Vec2,
    position: Vec3,
    gap: Vec3,
    normal_mm: f32,
    tangent_mm: f32,
}

impl Witness {
    fn report(self) -> Value {
        json!({
            "vertex":self.vertex,
            "uv":self.uv.to_array(),
            "position_m":self.position.to_array(),
            "gap_mm":(1000. * self.gap).to_array(),
            "normal_mm":self.normal_mm,
            "tangent_mm":self.tangent_mm,
        })
    }
}

pub fn report(lib: &Library) -> Result<Value> {
    let cast = lib
        .meta
        .metahuman_actor
        .as_ref()
        .context("missing fitted actor")?;
    let model = cast.models[0];
    let controls = poses();
    let full = lib.models[model as usize].meshes[0];
    let small = cast
        .portrait_mesh_for(model)
        .context("missing reduced live mesh")?;
    let triangles = |id: u32| {
        let m = lib.meshes[id as usize];
        let start = m.first_index as usize;
        lib.indices[start..start + m.index_count as usize]
            .chunks_exact(3)
            .map(move |t| [t[0], t[1], t[2]].map(|i| m.base_vertex as usize + i as usize))
            .filter(|t| t.iter().all(|&i| lib.hero_extra[i].attrs[3] == 0x11))
    };
    let mut cells = vec![Vec::<usize>::new(); SIDE * SIDE];
    let mut targets = Vec::<[Point; 3]>::new();
    for [a, b, c] in triangles(small) {
        let tri = [
            sample(lib, a, &controls)?,
            sample(lib, b, &controls)?,
            sample(lib, c, &controls)?,
        ];
        let [u, v, w] = tri.map(|p| p.uv);
        let [x0, y0] = cell(u.min(v).min(w));
        let [x1, y1] = cell(u.max(v).max(w));
        for y in y0..=y1 {
            for x in x0..=x1 {
                cells[y * SIDE + x].push(targets.len());
            }
        }
        targets.push(tri);
    }
    ensure!(!targets.is_empty(), "reduced mesh has no skin");
    let ids = triangles(full).flatten().collect::<BTreeSet<_>>();
    ensure!(!ids.is_empty(), "full mesh has no skin");
    let mut rest = Vec::new();
    let mut deviations = Vec::new();
    let mut tangent = Vec::new();
    let mut normal = Vec::new();
    let mut missed = [0usize; N];
    let mut motion: [Vec<f32>; N] = std::array::from_fn(|_| Vec::new());
    let mut displaced: [Vec<f32>; N] = std::array::from_fn(|_| Vec::new());
    for &id in &ids {
        let p = sample(lib, id, &controls)?;
        let [x, y] = cell(p.uv);
        let mut best = None;
        let mut closest = f32::INFINITY;
        for &id in &cells[y * SIDE + x] {
            let tri = &targets[id];
            let Some(w) = barycentric(p.uv, tri.map(|v| v.uv)) else {
                continue;
            };
            let gap = tri[0].pos * w.x + tri[1].pos * w.y + tri[2].pos * w.z - p.pos;
            // A shared chart edge can have two witnesses. Use the same
            // neutral triangle through all expressions, never reproject.
            if gap.length_squared() < closest {
                closest = gap.length_squared();
                best = Some((tri, w, gap));
            }
        }
        if let Some((_, _, gap)) = best {
            rest.push(1000. * gap.length());
            let (normal_mm, tangent_mm) = surface_error(lib.vertices[id].normal, gap)?;
            tangent.push(tangent_mm);
            normal.push(normal_mm.abs());
            deviations.push(Witness {
                vertex: id - lib.meshes[full as usize].base_vertex as usize,
                uv: p.uv, position: p.pos, gap, normal_mm, tangent_mm,
            });
        }
        for (case, dp) in p.motions.into_iter().enumerate() {
            if dp.length_squared() < 0.00015f32.powi(2) {
                continue;
            }
            let Some((tri, w, gap)) = best else {
                missed[case] += 1;
                continue;
            };
            let drift = tri[0].motions[case] * w.x
                + tri[1].motions[case] * w.y
                + tri[2].motions[case] * w.z
                - dp;
            motion[case].push(1000. * drift.length());
            displaced[case].push(1000. * (gap + drift).length());
        }
    }
    let mut neutral = summary(rest);
    ensure!(neutral.is_object(), "no covered skin to measure");
    neutral["absolute_normal"] = summary(normal);
    neutral["tangent"] = summary(tangent);
    let worst = |v: &mut [Witness], key: fn(&Witness) -> f32| {
        v.sort_by(|a, b| key(b).total_cmp(&key(a)));
        Value::Array(v.iter().take(12).copied().map(Witness::report).collect())
    };
    neutral["largest_gaps"] = worst(&mut deviations, |v| v.gap.length_squared());
    neutral["largest_normal_offsets"] = worst(&mut deviations, |v| v.normal_mm.abs());
    let mut actions = json!({});
    for (case, (d, posed)) in motion.into_iter().zip(displaced).enumerate() {
        ensure!(!d.is_empty(), "no motion samples for {}", CASES[case]);
        let inputs: Vec<_> = controls[case]
            .iter()
            .enumerate()
            .filter(|(_, w)| **w > 0.)
            .map(|(k, w)| (k, *w))
            .collect();
        actions[CASES[case]] = json!({"motion":summary(d),"posed":summary(posed),
            "uncovered":missed[case],"controls":inputs});
    }
    Ok(
        json!({"scope":"indexed skin, HD UV, sparse expression before skinning",
        "source":cast.source_head(0),"fit":cast.fitted_head(0),
        "full_samples":ids.len(),"uncovered":ids.len()-deviations.len(),"reduced_triangles":targets.len(),
        "reduced_total":lib.meshes[small as usize].index_count / 3,
        "neutral":neutral,"actions":actions}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn errors_keep_signed_normal_separate_from_chart_drift() {
        let (normal, tangent) = surface_error([0, -127, 0, 0], Vec3::new(0.003, 0.002, 0.004)).unwrap();
        assert!((normal + 2.).abs() < 1e-5 && (tangent - 5.).abs() < 1e-5);
        assert!(surface_error([0; 4], Vec3::ZERO).is_err());
    }

    #[test]
    fn diagonal_and_paired_correctives_are_independent() {
        assert_eq!(strength(&poses()[0], 0x8000 | 23 * 257), 1.);
        assert_eq!(strength(&poses()[1], 0x8000 | 23 * 257), 0.);
        assert_eq!(strength(&poses()[2], 0x8000 | (39 << 8) | 58), 0.);
        assert_eq!(strength(&poses()[3], 0x8000 | (39 << 8) | 58), 0.45 * 0.85);
    }
    #[test]
    fn round_vowel_moves_the_jaw_and_lips_without_a_dedicated_shape() {
        use eo_agents::morphs::{AK_JAW_OPEN, AK_MOUTH_FUNNEL, AK_MOUTH_PUCKER};
        let o = poses()[5];
        for k in [AK_JAW_OPEN, AK_MOUTH_FUNNEL, AK_MOUTH_PUCKER] {
            assert!(o[k] > 0.1 && o[k] <= 1.);
        }
    }
    #[test]
    fn chart_winding_does_not_change_the_sample() {
        let t = [Vec2::ZERO, Vec2::X, Vec2::Y];
        for tri in [t, [t[2], t[1], t[0]]] {
            let p = Vec2::new(0.23, 0.41);
            let w = barycentric(p, tri).unwrap();
            assert!((tri[0] * w.x + tri[1] * w.y + tri[2] * w.z).distance(p) < 1e-6);
            assert!(barycentric(Vec2::ONE, tri).is_none());
        }
        assert!(barycentric(Vec2::X, [Vec2::ZERO; 3]).is_none());
    }
}
