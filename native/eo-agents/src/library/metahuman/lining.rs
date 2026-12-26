//! Keep covered skin inside the fitted shirt during head and arm turns.
//! A rest-pose ray finds the triangle actually above each point. Only that
//! patch of skin shares the garment deformation. The exposed neck and arms
//! keep the original rig, as do outfits without a matching top.
use super::{AgentVertex, Mesh, envelope::normal};
use crate::pose_pool::{J_L_UARM, J_NECK, J_R_UARM};
use glam::{IVec3, Vec3};
use std::collections::HashMap;

const CELL: f32 = 0.040;
const CLEARANCE: f32 = 0.004;
const PROBE: f32 = 0.032;

fn cells(lo: Vec3, hi: Vec3) -> impl Iterator<Item = IVec3> {
    let a = (lo / CELL).floor().as_ivec3();
    let b = (hi / CELL).floor().as_ivec3();
    (a.x..=b.x)
        .flat_map(move |x| (a.y..=b.y).flat_map(move |y| (a.z..=b.z).map(move |z| IVec3::new(x, y, z))))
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
    for (point, share) in tri.into_iter().zip(w.map(|x| x * blend)).chain([(v, 1. - blend)]) {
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

pub(super) fn fit(mesh: &mut Mesh, bind: &[[f32; 3]]) {
    let width = (bind[J_L_UARM][0] - bind[J_R_UARM][0]).abs();
    if width <= 0. {
        return;
    }
    let vs = &mut mesh.tier.vertices;
    let mut bins: HashMap<IVec3, Vec<[usize; 3]>> = HashMap::new();
    let mut low = Vec3::splat(f32::MAX);
    let mut high = Vec3::splat(f32::MIN);
    for tri in mesh.tier.indices.chunks_exact(3) {
        let ids = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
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
            super::envelope::ease((p.x.abs() / width - 0.18) / 0.18)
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
            for ids in cells(a.min(b), a.max(b)).filter_map(|k| bins.get(&k)).flatten() {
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
    assert_eq!(v[3].weights.iter().copied().map(u16::from).sum::<u16>(), 255);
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
