use super::*;
use crate::survey_models::{self as trees, DATA, manifest};

/// One-sided leaf area of a mesh: each leaf triangle times what its tile keeps.
/// `canvas`: the close blades are cut to leaves; else tile 15 is all leaf.
fn drawn(m: &EzMesh, group: u8, canvas: bool) -> f32 {
    let wood = m.user.wood_triangles as usize;
    m.indices[wood * 3..]
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] = [0, 1, 2].map(|k| m.positions[t[k] as usize]);
            let n = cross(sub(b, a), sub(c, a));
            let uv = m.uvs[t[0] as usize];
            let blade = uv[0] >= 0.75 && uv[1] <= 0.25;
            let keep = match (blade, canvas) {
                (true, true) => CANVAS_COVER[group as usize],
                (true, false) => 1.,
                _ => SPRAY_COVER[group as usize],
            };
            0.5 * dot(n, n).sqrt() * keep
        })
        .sum()
}

/// The share of a level's card leaf that stands nearly edge-on to someone looking
/// level at the tree (a card showing under a fifth of its area), over twelve directions.
fn edge_on(m: &EzMesh) -> f32 {
    let wood = m.user.wood_triangles as usize;
    let cards: Vec<[V; 4]> = m.indices[wood * 3..]
        .chunks_exact(12)
        .map(|c| {
            std::array::from_fn(|t| {
                let [a, b, c] = [0, 1, 2].map(|k| m.positions[c[t * 3 + k] as usize]);
                mul(cross(sub(b, a), sub(c, a)), 0.5)
            })
        })
        .collect();
    let area = |c: &[V; 4]| c.iter().map(|&n| dot(n, n).sqrt()).sum::<f32>();
    let whole = 12. * cards.iter().map(area).sum::<f32>();
    let edge = (0..12).flat_map(|k| {
        let (s, c) = (k as f32 * std::f32::consts::PI / 6.).sin_cos();
        let shown = move |q: &&[V; 4]| q.iter().map(|&n| dot(n, [c, 0., s]).abs()).sum::<f32>() < 0.2 * area(q);
        cards.iter().filter(shown).map(area)
    });
    edge.sum::<f32>() / whole
}

fn mesh_bytes(m: &EzMesh, out: &mut Vec<u8>) {
    let n = m.positions.len() as u32;
    out.extend(n.to_le_bytes());
    out.extend((m.indices.len() as u32).to_le_bytes());
    out.extend(m.user.wood_triangles.to_le_bytes());
    for k in 0..n as usize {
        for v in m.positions[k].iter().chain(&m.colors[k]).chain(&m.uvs[k]) {
            out.extend(v.to_le_bytes());
        }
    }
    for i in &m.indices {
        out.extend(i.to_le_bytes());
    }
}

/// Sets the process's switches, so it runs in a private test process. With
/// `EO_LEAVES_DUMP=<dir>` it also writes the table and the twenty commonest
/// species' close, near and middle meshes, without and with the switch, for the
/// CPU preview and scripts/vegetation/measure-shade-factor.py.
#[test]
fn measured_leaves_keep_the_species_area_and_blade_at_every_level() -> anyhow::Result<()> {
    const CHILD: &str = "EO_TEST_MEASURED_LEAVES";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .env(CHILD, "1")
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .status()?;
        anyhow::ensure!(status.success(), "measured leaves failed");
        return Ok(());
    }
    trees::configure(true, true);
    trees::set_natural_leaves(true);
    trees::set_leaf_geometry(true);
    leaf_shapes::set(true);
    let meta = manifest()?;
    let records: Vec<Growth> = serde_json::from_reader(flate2::read::GzDecoder::new(DATA))?;
    let crowns = crate::survey_models::foliage::load(meta)?;
    let ez = EzData::get()?;
    assert_eq!(TABLE.len(), meta.rows.len());
    assert!(TABLE.iter().map(|r| r[0] as usize).eq(meta.rows.iter().copied()), "table rows");
    let dump = std::env::var_os("EO_LEAVES_DUMP").map(std::path::PathBuf::from);
    // species rows: London plane, Indian laurel fig, Victorian box, and the rest of the twenty commonest
    let common = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20];
    let mut report = String::new();
    let mut bytes = [0usize; 2];
    let mut peak = [[0usize; 4]; 2];
    // the most card leaf standing edge-on in any species' near and middle level
    let mut edge = [0f32; 2];
    // each level's least and most held share of the area, with the switch
    let mut held = [(f32::MAX, 0f32); 5];
    let mut wrong = Vec::new();
    for (on, measured) in [false, true].into_iter().enumerate() {
        leaf_shapes::set_measured(measured);
        assert_eq!(leaf_shapes::measured(), measured);
        for (g, crown) in records.iter().zip(&crowns) {
            let sp = species(crown, g)?;
            let mut levels = Vec::new();
            for level in 0..3 {
                levels.push(g.mesh(level, ez.bark, ez.bark, Some(crown))?);
            }
            levels.push(g.mesh_with_detail(0, ez.bark, ez.bark, Some(crown), true)?);
            let bake = leaf_shapes::plain(|| g.mesh_with_detail(0, ez.bark, ez.bark, Some(crown), true))?;
            for (l, m) in levels.iter().enumerate() {
                peak[on][l] = peak[on][l].max(m.triangles());
                bytes[on] += m.positions.len() * 32 + m.indices.len() * 4;
            }
            let area: Vec<f32> = levels
                .iter()
                .chain([&bake])
                .enumerate()
                .map(|(l, m)| drawn(m, sp.group, l != 4))
                .collect();
            if common.contains(&g.row) {
                report += &format!(
                    "{}\t{}\t{}\t{:.3}\t{:.1}\t{:?}\t{:?}\n",
                    on,
                    g.row,
                    g.key,
                    sp.blade,
                    sp.area,
                    area.iter().map(|a| (a * 10.).round() / 10.).collect::<Vec<_>>(),
                    levels.iter().map(|m| m.triangles()).collect::<Vec<_>>(),
                );
            }
            if common.contains(&g.row) {
                if let Some(dir) = &dump {
                    let mut out = Vec::new();
                    for l in [3, 0, 1] {
                        mesh_bytes(&levels[l], &mut out);
                    }
                    std::fs::write(dir.join(format!("{}-{on}.bin", g.row)), out)?;
                }
            }
            if !measured {
                continue;
            }
            for (l, m) in levels.iter().enumerate() {
                assert!(m.triangles() <= [2500, 420, 80, 38000][l], "{} level {l}: {}", g.key, m.triangles());
                assert!(m.indices.iter().all(|&i| (i as usize) < m.positions.len()));
                let wood = m.user.wood_vertex_count as usize;
                for (k, &[x, y, z]) in m.positions.iter().enumerate() {
                    assert!(x.hypot(z) <= WIDTH * 0.5 + 0.001 && y <= HEIGHT + 0.001, "{}", g.key);
                    if k >= wood {
                        assert!(y >= 4.299 && m.part[k] == 1, "{} {l}", g.key);
                    }
                }
            }
            // the close, near and middle crowns and the impostors' source hold the area
            for (l, low) in [(3, 0.75), (0, 0.75), (1, 0.6), (4, 0.7), (2, 0.3)] {
                let share = area[l] / sp.area;
                if !(low..1.3).contains(&share) {
                    wrong.push(format!("{} level {l} holds {share} of the area", g.key));
                }
                held[l] = (held[l].0.min(share), held[l].1.max(share));
            }
            for (l, most) in edge.iter_mut().enumerate() {
                let e = edge_on(&levels[l]);
                *most = most.max(e);
                if e >= 0.2 {
                    wrong.push(format!("{} level {l}: {e:.2} of the cards' leaf is edge-on", g.key));
                }
            }
            // close single leaves are the species' blade: a canvas polygon's mean length
            let m = &levels[3];
            let wood = m.user.wood_vertex_count as usize;
            let (mut sum, mut n) = (0., 0);
            let mut k = wood;
            while k + 7 <= m.positions.len() && m.uvs[k][0] >= 0.75 && m.uvs[k][1] <= 0.25 {
                let axis = sub(m.positions[k + 3], m.positions[k]);
                sum += dot(axis, axis).sqrt();
                n += 1;
                k += 7;
            }
            let blade = sum / n as f32 * CANVAS_BLADE[sp.group as usize];
            if !(0.8..1.15).contains(&(blade / sp.blade)) {
                wrong.push(format!("{}: close blade {blade} for {}", g.key, sp.blade));
            }
        }
    }
    println!("measured-leaves held shares, levels near mid far close bake: {held:.2?}");
    println!("measured-leaves most card leaf edge-on, near and middle: {edge:.2?}");
    println!("measured-leaves peaks off {:?} on {:?}; geometry bytes off {} on {}", peak[0], peak[1], bytes[0], bytes[1]);
    if let Some(dir) = dump {
        std::fs::write(dir.join("table.tsv"), report)?;
    }
    assert!(wrong.is_empty(), "{} wrong: {:#?}", wrong.len(), &wrong[..wrong.len().min(20)]);
    Ok(())
}

