use super::*;

fn ring(v: &[V]) -> V {
    mul(v[0..3].iter().copied().fold([0.; 3], add), 1. / 3.)
}

fn near(a: V, b: V) {
    let d = sub(a, b);
    assert!(dot(d, d) < 1e-10, "disconnected {a:?} {b:?}");
}

pub(super) fn geometry(t: &Tree, mesh: &EzMesh) -> Result<f32> {
    let mut trunk = MeshArrays::new("trunk");
    grove::trunk4(&mut trunk, t);
    let mut crown = MeshArrays::new("crown");
    let sphere = grove::icosphere(1);
    grove::crown4(&mut crown, t, &sphere, t.species.lumps);
    let n = mesh.positions.len();
    let wood = mesh.user.wood_vertex_count as usize;
    assert_eq!(mesh.user.seed, t.seed);
    assert_eq!(mesh.user.height_m, t.height);
    assert_eq!(mesh.user.half_crown_m, t.radius);
    assert_eq!(
        [
            mesh.normals.len(),
            mesh.colors.len(),
            mesh.uvs.len(),
            mesh.part.len()
        ],
        [n; 4]
    );
    assert_eq!(&mesh.indices[..trunk.indices.len()], trunk.indices);
    let bark = EzData::get()?.bark;
    let leaf = tile(15);
    for i in 0..n {
        let p = mesh.positions[i];
        assert!(p.iter().all(|v| v.is_finite()));
        assert!(mesh.colors[i].iter().all(|v| v.is_finite() && *v > 0.));
        let normal = mesh.normals[i];
        assert!((dot(normal, normal) - 1.).abs() < 1e-4);
        assert_eq!(mesh.part[i], u8::from(i >= wood));
        let rect = if i < wood { bark } else { leaf };
        let [u, v] = mesh.uvs[i];
        assert!(
            (rect.u0 as f32..=rect.u1 as f32).contains(&u)
                && (rect.v0 as f32..=rect.v1 as f32).contains(&v)
        );
    }
    let mut area = 0.;
    for (j, f) in mesh.indices.chunks_exact(3).enumerate() {
        let [a, b, c] = [f[0], f[1], f[2]].map(|i| {
            assert_eq!(
                mesh.part[i as usize],
                u8::from(j >= mesh.user.wood_triangles as usize)
            );
            mesh.positions[i as usize]
        });
        let normal = cross(sub(b, a), sub(c, a));
        assert!(dot(normal, normal) > 1e-16, "degenerate face {j}");
        if j >= mesh.user.wood_triangles as usize {
            area += dot(normal, normal).sqrt() * 0.5;
        }
    }
    for (i, p) in trunk.positions.chunks_exact(3).enumerate() {
        assert_eq!(mesh.positions[i], local(t, p));
        assert_eq!(mesh.colors[i], rgb(&trunk.colors[i * 3..]));
    }
    let mut stem = trunk.positions.len() / 3;
    let mut blade = wood;
    let mut worst = 0f32;
    let mut shoot_index = 0u64;
    for lobe in crown.positions.chunks_exact(3 * sphere.0.len()) {
        let vertices: Vec<_> = lobe.chunks_exact(3).map(|p| local(t, p)).collect();
        let b = Bounds::from(&vertices);
        let arm = &mesh.positions[stem..stem + 9];
        near(
            ring(arm),
            [
                0.,
                0.8 * (t.height * (t.species.crown_foot4 + 0.2)) as f32,
                0.,
            ],
        );
        let hub = mix(ring(&arm[3..]), ring(&arm[6..]), 0.8);
        stem += 9;
        let mut branches = vec![];
        for _ in 0..grove::icosphere(0).0.len() {
            let limb = &mesh.positions[stem..stem + 9];
            near(ring(limb), hub);
            branches.push(mix(ring(&limb[3..]), ring(&limb[6..]), 0.8));
            stem += 9;
        }
        let start = blade;
        for _ in 0..vertices.len() + sphere.1.len() {
            let shoot = &mesh.positions[stem..stem + 9];
            assert!(branches.iter().any(|&a| {
                let d = sub(ring(shoot), a);
                dot(d, d) < 1e-10
            }));
            let joint = ring(&shoot[3..]);
            let d = sub(ring(&shoot[6..]), joint);
            let seed = (u64::from(t.seed) << 32) | shoot_index;
            shoot_index += 1;
            let buds = 7 + (variation(seed, 0)[3] * 2.98) as usize;
            for _ in 0..buds {
                let p = mesh.positions[blade];
                let u = dot(sub(p, joint), d) / dot(d, d);
                assert!((0.0..=1.0).contains(&u));
                near(add(joint, mul(d, u)), p);
                blade += BLADE_VERTS;
            }
            stem += 9;
        }
        let leaves = &mesh.positions[start..blade];
        assert!(leaves.iter().all(|&p| b.contains(p)));
        let fit = Bounds::from(leaves);
        for i in 0..3 {
            let gap = (fit.lo[i] - b.lo[i]).max(b.hi[i] - fit.hi[i]);
            worst = worst.max(gap / (b.hi[i] - b.lo[i]));
        }
    }
    assert_eq!(stem, wood);
    assert_eq!(blade, n);
    assert!(area > 0.);
    Ok(worst)
}

// Check the actual merged landmark buffers, including the seam between
// adjacent owners. The floor still sees every tree, including coastal ones.
pub(super) fn legacy(landmark: &eo_landmarks::Landmark, owners: &[Tree], floor: &MeshArrays) {
    use eo_landmarks::Role;
    let draw = |key: &str| landmark.draws.iter().find(|d| d.key == key).unwrap();
    let ground = draw("floor");
    assert_eq!(ground.role, Role::Always);
    let floor = floor.freeze();
    assert_eq!(ground.mesh.positions, floor.positions);
    assert_eq!(ground.mesh.colors, floor.colors);
    assert_eq!(ground.mesh.normals, floor.normals);
    assert_eq!(ground.mesh.indices, floor.indices);
    let near = grove::icosphere(1);
    let far = grove::icosphere(0);
    for (key, role) in [
        ("crowns", Role::Near),
        ("trunks", Role::Near),
        ("far", Role::Far),
    ] {
        let d = draw(key);
        assert_eq!(d.role, role);
        let mut vertex = 0;
        let mut index = 0;
        for tree in owners {
            let mut source = MeshArrays::new(key);
            match key {
                "trunks" => grove::trunk4(&mut source, tree),
                "crowns" => grove::crown4(&mut source, tree, &near, tree.species.lumps),
                _ => grove::crown4(&mut source, tree, &far, 1),
            }
            let expected = source.freeze();
            let coords = 3 * vertex..3 * vertex + expected.positions.len();
            assert_eq!(&d.mesh.positions[coords.clone()], expected.positions);
            assert_eq!(&d.mesh.normals[coords.clone()], expected.normals);
            assert_eq!(&d.mesh.colors[coords], expected.colors);
            let range = index..index + expected.indices.len();
            assert!(
                d.mesh.indices[range]
                    .iter()
                    .copied()
                    .eq(expected.indices.iter().map(|i| i + vertex as u32))
            );
            vertex += expected.positions.len() / 3;
            index += expected.indices.len();
        }
        assert_eq!(index, d.mesh.indices.len());
        assert_eq!(vertex * 3, d.mesh.positions.len());
    }
}

// Orthographic diagnostic only. Report crown occupancy and holes against
// the old solid shell, without counting wood or claiming rendered visibility.
fn mask(points: &[V], indices: &[u32], b: Bounds, axis: usize) -> [u64; 64] {
    let x = (axis + 1) % 3;
    let y = (axis + 2) % 3;
    let mut rows = [0u64; 64];
    let project =
        |i: u32| [x, y].map(|j| (points[i as usize][j] - b.lo[j]) * 63. / (b.hi[j] - b.lo[j]));
    let edge = |[a, b]: [f32; 2], [c, d]: [f32; 2], [u, v]: [f32; 2]| {
        (c - a) * (v - b) - (d - b) * (u - a)
    };
    for f in indices.chunks_exact(3) {
        let [a, b, c] = [f[0], f[1], f[2]].map(project);
        let range =
            |i: usize| a[i].min(b[i]).min(c[i]) as usize..=a[i].max(b[i]).max(c[i]) as usize;
        for j in range(1) {
            for i in range(0) {
                let p = [i as f32 + 0.5, j as f32 + 0.5];
                let e = [edge(a, b, p), edge(b, c, p), edge(c, a, p)];
                if e.iter().all(|&n| n >= 0.) || e.iter().all(|&n| n <= 0.) {
                    rows[j] |= 1 << i;
                }
            }
        }
    }
    rows
}

pub(super) fn coverage(t: &Tree, mesh: &EzMesh) -> [(f32, f32); 3] {
    let mut crown = MeshArrays::new("crown");
    grove::crown4(&mut crown, t, &grove::icosphere(1), t.species.lumps);
    let shell: Vec<_> = crown
        .positions
        .chunks_exact(3)
        .map(|p| local(t, p))
        .collect();
    let b = Bounds::from(&shell);
    let leaves = &mesh.indices[mesh.user.wood_triangles as usize * 3..];
    std::array::from_fn(|axis| {
        let before = mask(&shell, &crown.indices, b, axis);
        let after = mask(&mesh.positions, leaves, b, axis);
        let count = before.iter().map(|r| r.count_ones()).sum::<u32>();
        let matched = before
            .iter()
            .zip(after)
            .map(|(a, b)| (a & b).count_ones())
            .sum::<u32>();
        let drawn = after.iter().map(|r| r.count_ones()).sum::<u32>();
        (
            matched as f32 / count as f32,
            (drawn - matched) as f32 / drawn as f32,
        )
    })
}
