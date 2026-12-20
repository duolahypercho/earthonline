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
