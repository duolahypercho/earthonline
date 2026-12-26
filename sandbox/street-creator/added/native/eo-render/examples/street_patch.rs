//! Prepare isolated street patches with the same palette and packed geometry
//! path as street::cook_pack. Verify feet and sign anchors on those triangles.
use anyhow::{Context, Result, ensure};
use eo_render::street::{self, StreetPalette};
use eo_street::sandbox::{Patch, SurfaceKind};
use serde_json::json;
use std::{collections::HashMap, path::PathBuf};

struct Probe {
    require: Option<&'static str>,
    id: String,
    point: [f32; 3],
    error: f32,
}
#[derive(Default)]
struct Scan {
    probes: Vec<Probe>,
    cells: HashMap<(i32, i32), Vec<usize>>,
    bytes: usize,
    tris: usize,
    tiles: usize,
    extra: usize,
}
fn cell(x: f32, z: f32) -> (i32, i32) {
    ((x * 0.25).floor() as i32, (z * 0.25).floor() as i32)
}

impl Scan {
    fn add(&mut self, id: String, point: [f32; 3]) {
        self.cells
            .entry(cell(point[0], point[2]))
            .or_default()
            .push(self.probes.len());
        self.probes.push(Probe {
            id,
            point,
            error: f32::INFINITY,
            require: None,
        });
    }
    fn start(&mut self, patch: &Patch) -> Result<()> {
        for (i, p) in patch.camera.iter().enumerate() {
            self.add(format!("frame-{}", i + 1), [p[0], p[1] - 1.6, p[2]]);
        }
        for p in patch.furniture["props"].as_array().context("props")? {
            if p.get("plates").is_none() {
                continue;
            }
            let q: [f64; 3] = serde_json::from_value(p["pos_xyz"].clone())?;
            self.add(
                p["id"].as_str().context("support")?.to_string(),
                [
                    (patch.origin[0] + q[0]) as f32,
                    (patch.origin[1] + q[2]) as f32,
                    (patch.origin[2] - q[1]) as f32,
                ],
            );
        }
        Ok(())
    }
    fn add_surfaces(&mut self, file: &std::path::Path) -> Result<()> {
        let path = file.join("surface_probes.json");
        if path.is_file() {
            let probes: Vec<(String, [f32; 3])> = serde_json::from_slice(&std::fs::read(path)?)?;
            for (i, (kind, point)) in probes.into_iter().enumerate() {
                let requirement = match kind.as_str() {
                    "walk" => "walk",
                    "rail" => "rail",
                    _ => anyhow::bail!("Unknown probe {kind}"),
                };
                self.add(format!("{kind}-{i}"), point);
                self.probes.last_mut().unwrap().require = Some(requirement);
                self.extra += 1;
            }
        }
        Ok(())
    }
    fn surface(&mut self, a: [f32; 3], b: [f32; 3], c: [f32; 3], kind: u8, walkable: bool) {
        let d = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
        if d.abs() < 1e-8 {
            return;
        }
        let lo = cell(a[0].min(b[0]).min(c[0]), a[2].min(b[2]).min(c[2]));
        let hi = cell(a[0].max(b[0]).max(c[0]), a[2].max(b[2]).max(c[2]));
        for x in lo.0..=hi.0 {
            for z in lo.1..=hi.1 {
                if let Some(ids) = self.cells.get(&(x, z)) {
                    for &i in ids {
                        let q = &mut self.probes[i];
                        let matching = match q.require {
                            Some("rail") => kind == SurfaceKind::Rail as u8,
                            Some("walk") => {
                                kind == SurfaceKind::Sidewalk as u8
                                    || kind == SurfaceKind::CurbTop as u8
                            }
                            _ => walkable,
                        };
                        if !matching {
                            continue;
                        }
                        let dx = q.point[0] - c[0];
                        let dz = q.point[2] - c[2];
                        let r = ((b[2] - c[2]) * dx + (c[0] - b[0]) * dz) / d;
                        let s = ((c[2] - a[2]) * dx + (a[0] - c[0]) * dz) / d;
                        let t = 1. - r - s;
                        if r.min(s).min(t) >= -1e-5 {
                            let height = a[1] * r + b[1] * s + c[1] * t;
                            q.error = q.error.min((height - q.point[1]).abs());
                        }
                    }
                }
            }
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(Into::into).collect();
    street::set_streetscape_look(true);
    let mut scans: HashMap<PathBuf, Scan> = HashMap::new();
    eo_street::sandbox::run(args.clone(), |file, patch, key, m| {
        let scan = scans.entry(file.into()).or_default();
        if scan.tiles == 0 {
            scan.start(patch)?;
            scan.add_surfaces(file)?;
        }
        let sem = street::tile_semantics(key, m).context("native sideband missing")?;
        let (vertices, tex, plain, ground, side) =
            street::to_gpu_with_semantics(m, Some(&sem), Some(&StreetPalette { base: 0 }));
        let side = side.context("packed sideband missing")?;
        ensure!(
            side.len() == vertices.len() && side.len() == m.positions.len(),
            "semantics count on {key:?}"
        );
        ensure!(
            tex.len() + plain.len() + ground.len() == m.indices.len(),
            "render index loss on {key:?}"
        );
        ensure!(
            tex.iter()
                .chain(&plain)
                .chain(&ground)
                .all(|&ix| (ix as usize) < vertices.len()),
            "invalid index on {key:?}"
        );
        ensure!(
            vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite())),
            "invalid packed position"
        );
        for (tri, layer) in m.indices.chunks_exact(3).zip(&m.layers) {
            let walkable = layer.walkable() && *layer != eo_street::Layer::Ground;
            let kind = side[tri[0] as usize].surface_kind;
            if walkable
                || (scan.extra > 0
                    && matches!(kind,s if s==SurfaceKind::Rail as u8 || s==SurfaceKind::CurbTop as u8 || s==SurfaceKind::Sidewalk as u8))
            {
                scan.surface(
                    vertices[tri[0] as usize].pos,
                    vertices[tri[1] as usize].pos,
                    vertices[tri[2] as usize].pos,
                    kind,
                    walkable,
                );
            }
        }
        scan.bytes += std::mem::size_of_val(vertices.as_slice())
            + std::mem::size_of_val(side.as_slice())
            + 4 * m.indices.len();
        scan.tris += m.indices.len() / 3;
        scan.tiles += 1;
        Ok(())
    })?;
    let mut bad = 0;
    for f in args {
        let sc = &scans[&f];
        let worst = sc.probes.iter().map(|q| q.error).fold(0.0f32, f32::max);
        let failures: Vec<_> = sc
            .probes
            .iter()
            .filter(|q| q.error > if q.require.is_some() { 0.002 } else { 0.04 })
            .map(|q| json!({"id":q.id,"point":q.point,"abs_error_m":q.error}))
            .collect();
        println!(
            "{}  packed {} MiB  {} probes  {:.4} m max error  {} failed",
            f.display(),
            sc.bytes / (1024 * 1024),
            sc.probes.len(),
            worst,
            failures.len()
        );
        bad += failures.len();
        if f.is_dir() {
            std::fs::write(
                f.join("packed.json"),
                serde_json::to_vec_pretty(&json!({
                "renderer":"eo_render::street::to_gpu_with_semantics", "tiles":sc.tiles,
                "triangles":sc.tris,"bytes":sc.bytes,"walk_frames":1800,"posts":sc.probes.len()-1800-sc.extra,"boarding_and_rail":sc.extra,
                "max_error_m":worst,"failures":failures}))?,
            )?;
        }
    }
    ensure!(bad == 0, "{bad} misplaced probes");
    Ok(())
}
