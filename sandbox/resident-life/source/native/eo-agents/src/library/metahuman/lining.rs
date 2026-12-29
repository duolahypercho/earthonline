// SPDX-License-Identifier: Apache-2.0
//! Keep covered skin inside the fitted shirt during head and arm turns.
//! A rest-pose ray finds the triangle actually above each point. Only that
//! patch of skin shares the garment deformation. The exposed neck and arms
//! keep the original rig, as do outfits without a matching top.
use super::{AgentVertex, HeroVertexExtra, Mesh};
use crate::pose_pool::{J_L_CLAV, J_L_UARM, J_NECK, J_R_CLAV, J_R_UARM, J_SPINE2};
use glam::{IVec3, Vec3};
use std::collections::HashMap;

// Keep the shirt edge and its immediate neighbours beside the exposed
// neck. Otherwise reduction bridges differently weighted panels and a
// jaw opening can pull the throat through the replacement triangles.
pub(super) fn lock_return(
    src: &super::CookedTier,
    extra: &[HeroVertexExtra],
    bind: &[[f32; 3]],
    fixed: &mut [bool],
) {
    let width = (bind[J_L_UARM][0] - bind[J_R_UARM][0]).abs();
    let neck = bind[J_NECK][1];
    let band = width * 0.12;
    const GAP: f32 = 0.006;
    let face: Vec<_> = src
        .vertices
        .iter()
        .filter(|v| {
            (v.pos[1] - neck).abs() <= band + GAP
                && crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN
        })
        .map(|v| Vec3::from(v.pos))
        .collect();
    let edge: Vec<_> = src
        .vertices
        .iter()
        .zip(extra)
        .map(|(v, e)| {
            matches!(e.attrs, [127, _, _, 0x59])
                && (v.pos[1] - neck).abs() <= band
                && v.joints
                    .into_iter()
                    .zip(v.weights)
                    .any(|(j, w)| j as usize == J_NECK && w >= 128)
                && face
                    .iter()
                    .any(|p| p.distance_squared(Vec3::from(v.pos)) <= GAP * GAP)
        })
        .collect();
    for tri in src.indices.chunks_exact(3) {
        if tri.iter().any(|&i| edge[i as usize]) {
            for &i in tri {
                fixed[i as usize] = true;
            }
        }
    }
}

fn ease(t: f32) -> f32 {
    let v = t.clamp(0., 1.);
    v * v * (3. - 2. * v)
}

fn normal(v: &AgentVertex) -> Vec3 {
    let [x, y, z, _] = v.normal;
    Vec3::new(x as f32, y as f32, z as f32).normalize_or(Vec3::Y)
}

const CELL: f32 = 0.040;
const CLEARANCE: f32 = 0.004;
const PROBE: f32 = 0.032;

fn cells(lo: Vec3, hi: Vec3) -> impl Iterator<Item = IVec3> {
    let a = (lo / CELL).floor().as_ivec3();
    let b = (hi / CELL).floor().as_ivec3();
    (a.x..=b.x).flat_map(move |x| {
        (a.y..=b.y).flat_map(move |y| (a.z..=b.z).map(move |z| IVec3::new(x, y, z)))
    })
}

// A rolled hem has two sides. Follow the facing one and reject grazing
// hits on adjacent panels. Allow for an existing overlap in the bind pose.
fn over(v: &AgentVertex, tri: &[AgentVertex; 3], best: f32) -> Option<(f32, [f32; 3])> {
    let n = normal(v);
    let [a, b, c] = tri.map(|q| Vec3::from(q.pos));
    let e = b - a;
    let f = c - a;
    let det = e.cross(f).dot(n);
    if det.abs() < 1.0e-10 {
        return None;
    }
    let rel = Vec3::from(v.pos) - a;
    let u = rel.cross(f).dot(n) / det;
    let t = e.cross(rel).dot(n) / det;
    let w = [1. - u - t, u, t];
    let d = (e * u + f * t - rel).dot(n);
    if w.iter().any(|&x| x < -0.0001) || !(-0.012..best).contains(&d) {
        return None;
    }
    let facing = normal(&tri[0]) * w[0] + normal(&tri[1]) * u + normal(&tri[2]) * t;
    (n.dot(facing) >= 0.38).then_some((d, w))
}

fn follow(v: AgentVertex, tri: [AgentVertex; 3], w: [f32; 3], d: f32, blend: f32) -> AgentVertex {
    let mut weights = [0.0f32; 256];
    for (point, share) in tri
        .into_iter()
        .zip(w.map(|x| x * blend))
        .chain([(v, 1. - blend)])
    {
        for (j, q) in point.joints.into_iter().zip(point.weights) {
            weights[j as usize] += share * f32::from(q);
        }
    }
    let mut out = v;
    out.joints = [0; 4];
    out.weights = [0; 4];
    let mut total = 0i32;
    for k in 0..4 {
        let (j, &amount) = weights
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        if amount < 0.5 {
            break;
        }
        out.joints[k] = j as u8;
        out.weights[k] = amount.round() as u8;
        total += i32::from(out.weights[k]);
        weights[j] = 0.;
    }
    // Do not drop a significant fifth influence at a joint junction.
    if total < 235 {
        return v;
    }
    out.weights[0] = (i32::from(out.weights[0]) + 255 - total) as u8;
    out.pos = (Vec3::from(v.pos) + normal(&v) * blend * (d - CLEARANCE).min(0.)).to_array();
    out
}

// The portrait shirt closes each opening with a fan. A flat fan across
// the throat cuts through the neck. It is also a false hit for the lining
// ray, which can pull a patch of skin a centimetre into the opening.
// Keep the rim and index order. Recess only the central closure under
// the lowest part of its rim so it still covers the view down the back.
fn recess_collar(mesh: &mut Mesh, neck: Vec3, width: f32) -> Option<usize> {
    let mut fans = HashMap::<usize, (usize, f32)>::new();
    let vs = &mesh.tier.vertices;
    for tri in mesh.tier.indices.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]].map(|i| i as usize);
        if !ids
            .iter()
            .all(|&i| matches!(mesh.extra[i].attrs, [127, _, _, 0x59]))
        {
            continue;
        }
        for k in 0..3 {
            let i = ids[k];
            if mesh.extra[i].attrs[2] != 0 {
                continue;
            }
            let p = Vec3::from(vs[i].pos);
            if (p - neck).length_squared() > (0.15 * width).powi(2) {
                continue;
            }
            let a = Vec3::from(vs[ids[(k + 1) % 3]].pos);
            let b = Vec3::from(vs[ids[(k + 2) % 3]].pos);
            if p.distance_squared(a).min(p.distance_squared(b)) < 0.025f32.powi(2) {
                continue;
            }
            let (count, low) = fans.entry(i).or_insert((0, f32::MAX));
            *count += 1;
            *low = low.min(a.y).min(b.y);
        }
    }
    let mut centers = fans.into_iter().filter(|(_, (count, _))| *count >= 24);
    let (i, (_, bottom)) = centers.next()?;
    if centers.next().is_some() {
        return None;
    }
    let v = &mut mesh.tier.vertices[i];
    v.pos[1] = v.pos[1].min(bottom - PROBE);
    Some(i)
}

pub(super) fn fit(mesh: &mut Mesh, bind: &[[f32; 3]]) {
    let width = (bind[J_L_UARM][0] - bind[J_R_UARM][0]).abs();
    if width <= 0. {
        return;
    }
    let collar = recess_collar(mesh, Vec3::from(bind[J_NECK]), width);
    let vs = &mut mesh.tier.vertices;
    let mut bins: HashMap<IVec3, Vec<[usize; 3]>> = HashMap::new();
    let mut low = Vec3::splat(f32::MAX);
    let mut high = Vec3::splat(f32::MIN);
    for tri in mesh.tier.indices.chunks_exact(3) {
        let ids = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if collar.is_some_and(|i| ids.contains(&i)) {
            continue;
        }
        if !ids
            .iter()
            .all(|&i| matches!(mesh.extra[i].attrs, [127, _, _, 0x59]))
        {
            continue;
        }
        let [a, b, c] = ids.map(|i| Vec3::from(vs[i].pos));
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        if (hi - lo).max_element() > 2. * CELL {
            continue;
        }
        low = low.min(lo);
        high = high.max(hi);
        for key in cells(lo, hi) {
            bins.entry(key).or_default().push(ids);
        }
    }
    if bins.is_empty() {
        return;
    }
    // The same point can have different UVs and normals at a seam. Keep
    // its new position and weights identical on both sides.
    let mut seam: HashMap<[u32; 3], AgentVertex> = HashMap::new();
    for (i, e) in mesh.extra.iter().enumerate() {
        if !matches!(e.attrs, [158, _, _, 0x11] | [150, _, _, 0x52]) {
            continue;
        }
        let v = vs[i];
        let p = Vec3::from(v.pos);
        if p.cmplt(low - PROBE).any() || p.cmpgt(high + PROBE).any() {
            continue;
        }
        // The face chart continues under the jersey at the base of the neck.
        // Its central vertices can carry more neck rotation than the panel
        // above them. Use the ray hit to distinguish covered skin from the
        // opening here. Keep the lateral falloff on the rest of the body.
        let blend = if e.attrs[3] == 0x11 && p.y < bind[J_NECK][1] {
            1.
        } else {
            ease((p.x.abs() / width - 0.18) / 0.18)
        };
        if blend <= 0. {
            continue;
        }
        let point = seam.entry(v.pos.map(f32::to_bits)).or_insert_with(|| {
            let n = normal(&v);
            let a = p - 0.012 * n;
            let b = p + PROBE * n;
            let mut best = PROBE;
            let mut hit = None;
            for ids in cells(a.min(b), a.max(b))
                .filter_map(|k| bins.get(&k))
                .flatten()
            {
                let tri = ids.map(|j| vs[j]);
                if let Some((d, w)) = over(&v, &tri, best) {
                    best = d;
                    hit = Some((tri, w));
                }
            }
            hit.map_or(v, |(tri, w)| follow(v, tri, w, best, blend))
        });
        vs[i].pos = point.pos;
        vs[i].joints = point.joints;
        vs[i].weights = point.weights;
    }
}

// Keep the neck edge of an authored shirt from following the upper arm
// through the throat. Redistribute only the existing shoulder influences
// on panels already driven primarily by the neck. The sleeve and torso
// retain their original rig, including all spine influence.
pub(super) fn anchor_collar(
    vertices: &mut [AgentVertex],
    extra: &[HeroVertexExtra],
    bind: &[[f32; 3]],
) {
    let width = (bind[J_L_UARM][0] - bind[J_R_UARM][0]).abs();
    if width <= 0. {
        return;
    }
    // The return at the collar can share a position and skinning with
    // the visible panel while carrying its own UV, occlusion and normal.
    // Pair by original rig as well as position so distinct layers stay free.
    let key = |v: &AgentVertex| (v.pos.map(f32::to_bits), v.joints, v.weights);
    let mut seam = HashMap::new();
    for (v, e) in vertices.iter_mut().zip(extra) {
        if !matches!(e.attrs, [127, _, 1..=255, 0x59]) || e.morph_vertex != u32::MAX {
            continue;
        }
        let Some(neck) = v.joints.iter().position(|&j| usize::from(j) == J_NECK) else {
            continue;
        };
        if v.joints.iter().zip(v.weights).any(|(&j, w)| {
            w > 0
                && !matches!(
                    usize::from(j),
                    J_NECK | J_SPINE2 | J_L_CLAV | J_R_CLAV | J_L_UARM | J_R_UARM
                )
        }) {
            continue;
        }
        let x = (v.pos[0] - bind[J_NECK][0]).abs() / width;
        let influence = ease((f32::from(v.weights[neck]) - 98.) / 52.) * ease((0.44 - x) / 0.14);
        let source = key(v);
        let mut transfer = 0;
        for (j, w) in v.joints.into_iter().zip(&mut v.weights) {
            let share = match usize::from(j) {
                J_L_UARM | J_R_UARM | J_L_CLAV | J_R_CLAV => 0.85,
                _ => continue,
            };
            let moved = (f32::from(*w) * influence * share).round() as u8;
            *w -= moved;
            transfer += moved;
        }
        v.weights[neck] += transfer;
        if transfer != 0 {
            seam.insert(source, v.weights);
        }
    }
    for (v, e) in vertices.iter_mut().zip(extra) {
        if matches!(e.attrs, [127, _, 0, 0x59])
            && e.morph_vertex == u32::MAX
            && let Some(&weights) = seam.get(&key(v))
        {
            v.weights = weights;
        }
    }
}

#[test]
fn portrait_collar_holds_the_seam_but_the_sleeve_follows_the_arm() {
    let mut bind = [[0.; 3]; 55];
    bind[J_L_UARM][0] = 0.2;
    bind[J_R_UARM][0] = -0.2;
    let mut panel = AgentVertex {
        pos: [0.06, 1.5, 0.03],
        joints: [J_NECK as u8, J_R_UARM as u8, J_R_CLAV as u8, J_SPINE2 as u8],
        weights: [160, 40, 45, 10],
        ..Default::default()
    };
    let shirt = HeroVertexExtra {
        attrs: [127, 0, 30, 0x59],
        morph_vertex: u32::MAX,
        ..Default::default()
    };
    let mut vertices = [panel; 6];
    vertices[1].uv[0] = 150;
    vertices[2].pos[0] = 0.19;
    vertices[3].weights = [55, 110, 80, 10];
    let mut extras = [shirt; 6];
    extras[4].morph_vertex = 31;
    extras[5].attrs = [158, 0, 30, 0x11];
    let before = vertices;
    anchor_collar(&mut vertices, &extras, &bind);
    panel.weights = [232, 6, 7, 10];
    assert_eq!(vertices[0], panel);
    panel.uv[0] = 150;
    assert_eq!(vertices[1], panel);
    assert_eq!(&vertices[2..], &before[2..]);
}

#[test]
fn portrait_collar_recesses_only_the_internal_neck_fan() {
    let neck = Vec3::Y * 1.5;
    let mut mesh = Mesh {
        tier: Default::default(),
        extra: vec![],
        morphs: Default::default(),
    };
    // A neck closure, a sleeve closure, and an ordinary short panel.
    for (center, count) in [
        (neck, 40u32),
        (neck + Vec3::X * 0.22, 40),
        (neck + Vec3::Z * 0.01, 5),
    ] {
        let base = mesh.tier.vertices.len() as u32;
        let mut add = |p: Vec3| {
            mesh.tier.vertices.push(AgentVertex {
                pos: p.to_array(),
                ..Default::default()
            });
            mesh.extra.push(crate::HeroVertexExtra {
                attrs: [127, 70, 0, 0x59],
                ..Default::default()
            });
        };
        add(center);
        for n in 0..count {
            let (x, z) = (n as f32 * std::f32::consts::TAU / count as f32).sin_cos();
            add(center + Vec3::new(x * 0.08, -0.02 * z, z * 0.07));
            mesh.tier
                .indices
                .extend([base, base + n + 1, base + (n + 1) % count + 1]);
        }
    }
    let before = mesh.tier.vertices.clone();
    let indices = mesh.tier.indices.clone();
    assert_eq!(recess_collar(&mut mesh, neck, 0.34), Some(0));
    assert!((mesh.tier.vertices[0].pos[1] - (neck.y - 0.02 - PROBE)).abs() < 1.0e-6);
    for (a, b) in mesh.tier.vertices[1..].iter().zip(&before[1..]) {
        assert_eq!(a.pos, b.pos);
    }
    assert_eq!(mesh.tier.indices, indices);
}

#[test]
fn portrait_collar_moves_with_its_panel_and_leaves_the_open_neck_free() {
    use crate::HeroVertexExtra;
    use crate::vehicles::pack_normal;
    let vertex = |pos, j| AgentVertex {
        pos,
        joints: [j, 0, 0, 0],
        weights: [255, 0, 0, 0],
        normal: pack_normal(Vec3::Z),
        ..Default::default()
    };
    let top = HeroVertexExtra {
        attrs: [127, 0, 0, 0x59],
        ..Default::default()
    };
    let covered = HeroVertexExtra {
        attrs: [158, 0, 0, 0x11],
        ..Default::default()
    };
    let skin = vertex([0.141, 1.45, -0.001], 4);
    let mut other = skin;
    other.uv[0] = 123;
    other.normal = pack_normal(Vec3::new(0.1, 0., 0.995));
    let open = vertex([0.14, 1.49, -0.003], 4);
    let mut mesh = Mesh {
        tier: crate::people::CookedTier {
            vertices: vec![
                vertex([0.12, 1.43, 0.], 3),
                vertex([0.16, 1.43, 0.], 3),
                vertex([0.14, 1.47, 0.], 10),
                skin,
                other,
                open,
                vertex([-0.01, 1.43, 0.], 3),
                vertex([0.01, 1.43, 0.], 3),
                vertex([0., 1.47, 0.], 3),
                vertex([0., 1.45, -0.002], 4),
                vertex([0., 1.48, -0.002], 4),
            ],
            indices: vec![0, 1, 2, 6, 7, 8],
            ..Default::default()
        },
        extra: vec![
            top, top, top, covered, covered, covered, top, top, top, covered, covered,
        ],
        morphs: Default::default(),
    };
    let mut bind = [[0.; 3]; 55];
    bind[J_NECK][1] = 1.51;
    bind[J_L_UARM][0] = 0.15;
    bind[J_R_UARM][0] = -0.15;
    fit(&mut mesh, &bind);
    let v = &mesh.tier.vertices;
    assert!((v[3].pos[2] + CLEARANCE).abs() < 1e-6);
    assert_eq!(v[3].pos, v[4].pos);
    assert_eq!(v[3].weights, v[4].weights);
    assert_eq!(
        v[3].weights.iter().copied().map(u16::from).sum::<u16>(),
        255
    );
    assert_eq!(v[4].uv[0], 123);
    assert_eq!(v[5].pos, open.pos);
    assert_eq!(v[5].joints, open.joints);
    assert_eq!(v[9].joints, v[6].joints);
    assert_eq!(v[9].weights, v[6].weights);
    assert!((v[9].pos[2] + CLEARANCE).abs() < 1e-6);
    assert_eq!(v[10].joints[0], 4);
    assert_eq!(v[10].pos, [0., 1.48, -0.002]);
    let moved = |joint| if joint == 10 { 0.014 } else { 0. };
    let delta: f32 = v[3]
        .joints
        .into_iter()
        .zip(v[3].weights)
        .map(|(j, w)| moved(j) * f32::from(w) / 255.)
        .sum();
    assert!((delta - 0.007).abs() < 0.0001);
}

#[test]
fn portrait_collar_propagates_only_to_the_matching_return() {
    let mut bind = [[0.; 3]; 55];
    bind[J_L_UARM][0] = 0.20;
    bind[J_R_UARM][0] = -0.20;
    let v = AgentVertex {
        pos: [0.05, 1.48, 0.01],
        joints: [J_NECK as u8, J_L_CLAV as u8, 0, 0],
        weights: [172, 83, 0, 0],
        ..Default::default()
    };
    let front = HeroVertexExtra {
        attrs: [127, 0, 120, 0x59],
        morph_vertex: u32::MAX,
        ..Default::default()
    };
    let rim = HeroVertexExtra {
        attrs: [127, 0, 0, 0x59],
        ..front
    };
    let mut vs = [v; 4];
    vs[0].uv[0] = 422;
    vs[2].weights = [171, 84, 0, 0];
    vs[3].pos[1] -= 0.001;
    anchor_collar(&mut vs, &[rim, front, rim, rim], &bind);
    assert_eq!(vs[0].uv[0], 422);
    assert_eq!(vs[0].weights, vs[1].weights);
    assert!(vs[0].weights[0] > 172);
    assert_eq!(vs[2].weights, [171, 84, 0, 0]);
    assert_eq!(vs[3].weights, v.weights);
}
