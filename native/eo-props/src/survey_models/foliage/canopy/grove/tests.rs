use super::*;
mod checks;
use grove::{Ground, SITES, Summit, TEA_TREE, UNDERSTORY};

// Replay the owning crate's build_all inputs before landmark batching.
// Keep the gate independent of process-wide rendering switches.
fn sites() -> Result<Vec<(&'static str, Vec<(usize, Tree)>)>> {
    let paths = eo_data::DataPaths::discover()?;
    let root = &paths.repo_root;
    let ca = eo_data::CaStandards::load(&paths)?;
    let grid = eo_data::ElevationGrid::load(&paths)?;
    let height_at = |x, z| grid.sample(x, z);
    let js = eo_landmarks::LandmarksJs::get();
    let scale = eo_data::groundscale::scale();
    let centres: Vec<_> = SITES
        .iter()
        .map(|site| {
            let a = &js.registry[site.landmark].anchor;
            (
                [
                    a["x"].as_f64().unwrap() * scale,
                    a["z"].as_f64().unwrap() * scale,
                ],
                site.reach_m,
            )
        })
        .collect();
    let lane = ca.metric(eo_data::standards::CITY_LANE_ID)?;
    let (ways, buildings) = grove::city_near(root, &centres, lane)?;
    let (greens, _) = eo_landmarks::plaza::load_areas(root)?;
    let lots = grove::load_lots(root)?;
    let cover = eo_data::LandCover::load(&paths)?;
    let tree_cover = |x, z| cover.class_at(x, z) == grove::WORLDCOVER_TREE;
    let mut out = vec![];
    for (site, (c, reach)) in SITES.iter().zip(centres) {
        let near = |ring: &[[f64; 2]]| {
            (0..2).all(|i| {
                ring.iter().any(|p| p[i] >= c[i] - reach)
                    && ring.iter().any(|p| p[i] <= c[i] + reach)
            })
        };
        let ground = Ground {
            greens: greens
                .iter()
                .filter(|a| {
                    eo_landmarks::ground_cover::tree_class_of(&a.kind) > 0 && near(&a.polygon)
                })
                .map(|a| (a.polygon.clone(), a.holes.clone()))
                .collect(),
            lots: lots.iter().filter(|l| near(l)).cloned().collect(),
            ways: &ways,
            buildings: &buildings,
            tree_cover: &tree_cover,
            height_at: &height_at,
        };
        let summit = (site.landmark == "coit-tower").then(|| Summit {
            y: height_at(c[0], c[1]).unwrap(),
            lift_m: js.buildings["coit-tower"]["dimensions"]["lidarMedianM"]
                .as_f64()
                .unwrap_or(6.0),
            lot: grove::summit_lot(c, &ground.lots),
        });
        let trees = grove::plant4(site, c, &ground, summit.as_ref());
        let (original, models) = grove::split_for_models(&trees);
        let count = |name: &str| original.iter().filter(|t| t.species.name == name).count();
        eprintln!(
            "{} total={} coastal={} tea={} understory={}",
            site.id,
            trees.len(),
            models.len(),
            count(TEA_TREE.name),
            count(UNDERSTORY.name)
        );
        let expected = match site.id {
            "grove-pioneer-park" => [570, 403, 71, 96],
            "grove-mount-sutro" => [1269, 1131, 0, 138],
            _ => panic!("unreviewed site"),
        };
        assert_eq!(
            [
                trees.len(),
                models.len(),
                count(TEA_TREE.name),
                count(UNDERSTORY.name)
            ],
            expected
        );
        let landmark = grove::landmark4_with(site, c, &original, &trees, &height_at).unwrap();
        let spans = grove::low_sources(site, &trees, &landmark).expect("unaltered landmark split");
        assert_eq!(spans.len(), original.len());
        for src in &spans {
            assert_eq!(trees[src.ordinal].at, src.tree.at);
            assert_eq!(trees[src.ordinal].seed, src.tree.seed);
        }
        checks::legacy(
            &landmark,
            &original,
            &grove::forest_floor(&trees, "floor", &height_at),
        );
        let originals: Vec<_> = trees
            .into_iter()
            .enumerate()
            .filter(|(_, t)| grove::coastal_model(t).is_none())
            .collect();
        assert_eq!(originals.len(), original.len());
        for ((_, t), owner) in originals.iter().zip(original) {
            assert_eq!(
                (t.at, t.seed, t.radius, t.height, t.species.name),
                (
                    owner.at,
                    owner.seed,
                    owner.radius,
                    owner.height,
                    owner.species.name
                )
            );
        }
        out.push((site.id, originals));
    }
    Ok(out)
}

#[test]
fn census() -> Result<()> {
    let tea = tea_sprigs()?;
    assert_eq!(tea.0.row, 67);
    let mut worst = 0f32;
    let mut seen = std::collections::HashSet::new();
    let mut coverage = vec![];
    let mut bytes = 0;
    let mut spill = vec![];
    let mut tris = vec![];
    for (id, trees) in sites()? {
        for (ordinal, t) in &trees {
            assert!(seen.insert((id, *ordinal)));

            if t.species.name == TEA_TREE.name {
                let mesh = low_tea(t, &tea)?;
                worst = worst.max(checks::geometry(t, &mesh)?);
                for (matched, extra) in checks::coverage(t, &mesh) {
                    coverage.push(matched);
                    spill.push(extra);
                }
                tris.push(mesh.triangles());
                bytes += std::mem::size_of_val(mesh.positions.as_slice())
                    + std::mem::size_of_val(mesh.normals.as_slice())
                    + std::mem::size_of_val(mesh.colors.as_slice())
                    + std::mem::size_of_val(mesh.uvs.as_slice())
                    + std::mem::size_of_val(mesh.part.as_slice())
                    + std::mem::size_of_val(mesh.indices.as_slice());
                let repeat = low_tea(t, &tea)?;
                assert_eq!(mesh.positions, repeat.positions);
                assert_eq!(mesh.indices, repeat.indices);
                assert_eq!(mesh.colors, repeat.colors);
                assert_eq!(mesh.uvs, repeat.uvs);
                assert_eq!(mesh.normals, repeat.normals);
                assert_eq!(mesh.part, repeat.part);
                assert_eq!(mesh.user, repeat.user);
            } else {
                assert_eq!(t.species.name, UNDERSTORY.name);
                assert!(low_tea(t, &tea).is_err());
            }
        }
    }
    assert_eq!(seen.len(), 305);
    assert_eq!(coverage.len(), 213);
    coverage.sort_by(f32::total_cmp);
    spill.sort_by(f32::total_cmp);
    tris.sort();
    // CPU regression guards for this pinned sample. These do not establish
    // acceptable visual quality, animation, page coverage or frame cost.
    assert!(worst < 0.025);
    assert!(coverage[0] > 0.45 && coverage[106] > 0.70);
    assert!(spill[212] < 0.08);
    eprintln!(
        "triangles min/median/max={}/{}/{} total={} spill median/max={:.4}/{:.4}",
        tris[0],
        tris[35],
        tris[70],
        tris.iter().sum::<usize>(),
        spill[106],
        spill[212]
    );
    eprintln!(
        "max inward gap={worst:.4} CPU raw mesh bytes={bytes} projected leaf coverage min/median/max={:.4}/{:.4}/{:.4}",
        coverage[0], coverage[106], coverage[212]
    );
    Ok(())
}

#[test]
fn attached_sources() -> Result<()> {
    check_attached_sources(GroveCook::default(), false)
}

#[test]
fn ovate_attached_sources() -> Result<()> {
    check_attached_sources(GroveCook::with_ovate_blades(true), true)
}

fn check_attached_sources(mut cook: GroveCook, enabled: bool) -> Result<()> {
    let mut tally = [[0usize; 5]; 2];
    let mut projected = [vec![], vec![]];
    for (_, trees) in sites()? {
        for (ordinal, t) in trees {
            let fit = cook
                .cook(&t)
                .map_err(|e| anyhow::anyhow!("{ordinal} {}: {e}", t.species.name))?;
            let mesh = &fit.mesh;
            let wood = mesh.user.wood_vertex_count as usize;
            let ovate = enabled && t.species.name == UNDERSTORY.name;
            assert_eq!(fit.ovate_blades, ovate);
            let (n, verts) = match fit.kind {
                GroveKind::Tea => (0, 7),
                GroveKind::Understory if ovate => (1, 6),
                GroveKind::Understory => (1, 4),
            };
            let x = &mut tally[n];
            x[0] += 1;
            x[1] += fit.joints.len();
            x[2] = x[2].max(mesh.positions.len());
            x[3] = x[3].max(mesh.indices.len());
            x[4] += mesh.positions.len() * 32 + mesh.indices.len() * 4;
            assert_eq!(wood + verts * fit.joints.len(), mesh.positions.len());
            let mut used = vec![false; wood];
            for tri in mesh.indices[..3 * mesh.user.wood_triangles as usize].chunks_exact(3) {
                for &v in tri {
                    used[v as usize] = true;
                }
            }
            for (j, a) in fit.joints.iter().enumerate() {
                assert!(used[a.support as usize]);
                assert_eq!(a.root as usize, wood + j * verts);
                assert_eq!(
                    mesh.positions[a.root as usize].map(f32::to_bits),
                    mesh.positions[a.support as usize].map(f32::to_bits)
                );
            }
            for tri in mesh.indices.chunks_exact(3) {
                let p = |k: usize| mesh.positions[tri[k] as usize];
                let v = cross(sub(p(1), p(0)), sub(p(2), p(0)));
                assert!(dot(v, v) > 1e-16, "degenerate {ordinal}");
            }
            let mut crown = MeshArrays::new("crown");
            grove::crown4(&mut crown, &t, &grove::icosphere(1), 3);
            let mut cursor = 0;
            for (l, lobe) in crown.positions.chunks_exact(3 * 42).enumerate() {
                let b = Bounds::from(
                    &lobe
                        .chunks_exact(3)
                        .map(|p| local(&t, p))
                        .collect::<Vec<_>>(),
                );
                let start = cursor;
                for j in 0..122 {
                    cursor += if ovate {
                        8
                    } else if n == 1 {
                        12
                    } else {
                        7 + (variation((u64::from(t.seed) << 32) | ((122 * l + j) as u64), 0)[3]
                            * 2.98) as usize
                    };
                }
                let blades = &mesh.positions[wood + start * verts..wood + cursor * verts];
                assert!(blades.iter().all(|&p| b.contains(p)));
                let fit_b = Bounds::from(blades);
                for k in 0..3 {
                    let gap =
                        (fit_b.lo[k] - b.lo[k]).max(b.hi[k] - fit_b.hi[k]) / (b.hi[k] - b.lo[k]);
                    assert!(gap < 0.025, "{ordinal} {gap}");
                }
            }
            for (coverage, spill) in checks::coverage(&t, mesh) {
                projected[n].push(coverage);
                assert!(
                    coverage > 0.45 && spill < 0.08,
                    "{ordinal} {coverage} {spill}"
                );
            }
        }
    }
    for c in &mut projected {
        c.sort_by(f32::total_cmp);
        eprintln!("attached coverage min={} median={}", c[0], c[c.len() / 2]);
        assert!(c[c.len() / 2] > 0.70);
    }
    eprintln!("grove totals {tally:?}");
    assert_eq!([tally[0][0], tally[1][0]], [71, 234]);
    Ok(())
}

fn identical_fit(a: &GroveFit, b: &GroveFit) {
    assert_eq!(a.kind, b.kind);
    assert_eq!(a.ovate_blades, b.ovate_blades);
    assert_eq!(a.joints, b.joints);
    assert_eq!(a.mesh.user, b.mesh.user);
    assert_eq!(a.mesh.indices, b.mesh.indices);
    assert_eq!(a.mesh.part, b.mesh.part);
    assert_eq!(a.mesh.positions, b.mesh.positions);
    assert_eq!(a.mesh.normals, b.mesh.normals);
    assert_eq!(a.mesh.colors, b.mesh.colors);
    assert_eq!(a.mesh.uvs, b.mesh.uvs);
}

#[test]
fn ovate_wings_and_wind_coordinates() -> Result<()> {
    let tree = Tree {
        at: [0.; 3],
        height: 3.5,
        radius: 2.2,
        species: UNDERSTORY,
        seed: 795_339_225,
    };
    let mut cook = GroveCook::with_ovate_blades(true);
    let fit = cook.cook(&tree)?;
    let old = GroveCook::default().cook(&tree)?;
    identical_fit(&old, &GroveCook::with_ovate_blades(false).cook(&tree)?);
    let tea = Tree {
        species: TEA_TREE,
        ..tree
    };
    identical_fit(&GroveCook::default().cook(&tea)?, &cook.cook(&tea)?);
    identical_fit(&fit, &cook.cook(&tree)?);

    let m = &fit.mesh;
    assert_eq!(
        (old.mesh.positions.len(), old.mesh.indices.len()),
        (23_433, 54_144)
    );
    assert_eq!((m.positions.len(), m.indices.len()), (22_335, 56_340));
    assert_eq!(m.triangles(), old.mesh.triangles() + 732);
    let triangles = &m.indices[m.user.wood_triangles as usize * 3..];
    assert_eq!(fit.joints.len(), 8 * 366);
    assert_eq!(triangles.len(), fit.joints.len() * 12);
    let mut supports = std::collections::HashSet::new();
    let mut shoulders = [
        std::collections::HashSet::new(),
        std::collections::HashSet::new(),
    ];
    for (joint, faces) in fit.joints.iter().zip(triangles.chunks_exact(12)) {
        assert!(supports.insert(joint.support));
        let i = joint.root as usize;
        let p = &m.positions[i..i + 6];
        let uv = &m.uvs[i..i + 6];
        let n = m.normals[i];
        let axis = sub(p[3], p[0]);
        let wing = cross(n, axis);
        let l2 = dot(axis, axis);
        assert_eq!((uv[0], uv[3]), ([0.5, 0.], [0.5, 1.]));
        for (j, sign) in [(1, -1.), (2, -1.), (4, 1.), (5, 1.)] {
            let offset = sub(p[j], p[0]);
            let reach = dot(offset, axis) / l2;
            let side = sign * dot(offset, wing) / l2;
            // Each shoulder must turn the silhouette. Inserting extra
            // vertices into straight diamond edges leaves a zero turn.
            let incoming = sub(p[j], p[j - 1]);
            let outgoing = sub(p[(j + 1) % 6], p[j]);
            assert!(dot(cross(incoming, outgoing), n) > 0.01 * l2);
            assert!(side > 0.5 * reach.min(1. - reach));
            assert!(dot(offset, n) < 0.);
            assert!((reach - uv[j][1]).abs() < 1e-4);
            assert!(uv[j].iter().all(|&v| (0.0..=1.0).contains(&v)));
        }
        for (bins, j) in shoulders.iter_mut().zip([1, 2]) {
            bins.insert((uv[j][1] * 100.) as u32);
        }
        for tri in faces.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|v| v as usize - i);
            let area = (uv[b][0] - uv[a][0]) * (uv[c][1] - uv[a][1])
                - (uv[c][0] - uv[a][0]) * (uv[b][1] - uv[a][1]);
            assert!(area.abs() > 1e-5);
            let face = cross(sub(p[b], p[a]), sub(p[c], p[a]));
            for k in [a, b, c] {
                let normal = m.normals[i + k];
                assert!((dot(normal, normal) - 1.).abs() < 1e-4);
                assert!(dot(normal, face) > 0.);
            }
        }
    }
    assert!(shoulders.iter().all(|bins| bins.len() >= 8));
    Ok(())
}
