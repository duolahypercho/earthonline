//! Optional source-backed scenery for the resident street sandbox.
//! This is a render-only extension. It never enters the street graph,
//! building collision, playable terrain or pedestrian support index.
use super::*;
use crate::{Layer, SurfaceTile, TileMesh};
use eo_streetscape::{SurfaceKind, VertexSemantics};

pub type Shell = (Vec<[f64; 2]>, f64, f64, [u8; 3], bool);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Seam {
    #[default]
    Underlap,
    Measured,
}

#[derive(Deserialize)]
pub struct Horizon {
    version: u8,
    /// Older packs used a four-metre underlap. New packs already contain
    /// their clipped and height-matched native boundary.
    #[serde(default)]
    seam: Seam,
    origin: [f64; 3],
    delta: Vec<[i32; 3]>,
    cover: Vec<u8>,
    faces: Vec<[u32; 4]>,
    /// Sparse, unshared land-cover classes on measured unpaved faces.
    #[serde(default)]
    pub shore_near: Vec<([[i32; 2]; 3], u8)>,
    #[serde(default)]
    shore_far: Vec<(usize, u8)>,
    pub buildings: Vec<Shell>,
    pub trees: Vec<[i32; 4]>,
    /// Near, non-street canopy from the terrain dressing pass. Keep the
    /// same root and overall height as the inspected street scene.
    #[serde(default)]
    pub hillside: Vec<[i32; 4]>,
}

impl Horizon {
    pub fn load(folder: &Path, origin: [f64; 3]) -> Result<Option<Self>> {
        let path = folder.join("horizon.eo.json.gz");
        if !path.try_exists()? {
            return Ok(None);
        }
        let stream = GzDecoder::new(BufReader::new(fs::File::open(&path)?));
        Self::decode(stream, origin).map(Some)
    }

    fn decode(input: impl Read, origin: [f64; 3]) -> Result<Self> {
        const MAX: u64 = 64 * 1024 * 1024;
        let mut bytes = Vec::new();
        input.take(MAX + 1).read_to_end(&mut bytes)?;
        ensure!(bytes.len() as u64 <= MAX, "oversized horizon");
        let data: Self = serde_json::from_slice(&bytes)?;
        ensure!(
            data.version == 1 && data.origin == origin,
            "mismatched horizon origin or format"
        );
        ensure!(
            !data.faces.is_empty()
                && data.cover.len() == data.delta.len()
                && data.faces.len() <= 500_000
                && data.delta.len() <= 350_000,
            "invalid horizon mesh"
        );
        ensure!(
            data.faces
                .iter()
                .all(|v| v[3] <= 2 && v[..3].iter().all(|&i| (i as usize) < data.delta.len())),
            "invalid horizon triangle or material"
        );
        ensure!(
            data.shore_near.len() <= 300_000
                && data.shore_near.windows(2).all(|w| w[0].0 < w[1].0)
                && data
                    .shore_near
                    .iter()
                    .all(|(key, class)| (1..=4).contains(class)
                        && key[0] < key[1]
                        && key[1] < key[2]
                        && key.iter().flatten().all(|v| v.unsigned_abs() <= 2_048_000)),
            "invalid local land cover"
        );
        ensure!(
            data.shore_far.windows(2).all(|w| w[0].0 < w[1].0)
                && data.shore_far.iter().all(|&(i, k)| (1..=4).contains(&k)
                    && data.faces.get(i).is_some_and(
                        |f| f[3] == 0 && f[..3].iter().all(|j| data.cover[*j as usize] != 80)
                    )),
            "invalid distant land cover"
        );
        for (p, low, high, _, _) in &data.buildings {
            ensure!(
                p.len() >= 3
                    && p.len() < 4096
                    && low < high
                    && *low >= -3000.
                    && *high <= 3000.
                    && p.iter().flatten().all(|x| x.abs() <= 3000.),
                "invalid distant footprint"
            );
        }
        ensure!(
            data.trees.iter().chain(&data.hillside).all(|t| (1000..=100000).contains(&t[3])
                && t[..3].iter().all(|v| v.unsigned_abs() <= 3000000)),
            "invalid canopy sample"
        );
        Ok(data)
    }

    /// Dry sand, scrub, grass and bare soil on the scoped terrain.
    pub fn shore_color(class: u8) -> Option<[u8; 3]> {
        Some(match class {
            1 => [187, 173, 138],
            2 => [92, 111, 69],
            3 => [103, 139, 71],
            4 => [150, 133, 103],
            _ => return None,
        })
    }

    /// Reconstruct at the same world precision as near street vertices.
    /// Source triangles share one index at every parcel cut. Split vertex
    /// attributes at material changes but retain the shared positions.
    pub fn tiles(&self) -> Result<BTreeMap<(i32, i32), TileMesh>> {
        self.joined_tiles(std::iter::empty())
    }

    /// Fit the two underlapping bands to the resident near surface.
    /// The rest of the scene, including its registered buildings, keeps
    /// the original DEM heights and dimensions.
    pub fn joined_tiles(
        &self,
        near: impl IntoIterator<Item = [[f32; 3]; 3]>,
    ) -> Result<BTreeMap<(i32, i32), TileMesh>> {
        use std::collections::HashMap;
        let mut points = Vec::with_capacity(self.delta.len());
        let mut current = [0_i64; 3];
        for d in &self.delta {
            for j in 0..3 {
                current[j] += i64::from(d[j]);
            }
            ensure!(
                current.iter().all(|x| x.unsigned_abs() <= 3_000_000),
                "distant vertex beyond patch context"
            );
            let [x, y, z] = current.map(|v| v as f64 * 0.001);
            points.push([
                (self.origin[0] + x) as f32,
                (self.origin[1] + z) as f32,
                (self.origin[2] - y) as f32,
            ]);
        }
        if self.seam == Seam::Underlap {
            join(&mut points, self.origin, near);
        }
        let mut tris = Vec::with_capacity(self.faces.len());
        let mut normal = vec![[0_f64; 3]; points.len()];
        let mut classes = vec![0u8; self.faces.len()];
        for &(k, class) in &self.shore_far {
            classes[k] = class;
        }
        for (&[a, b, c, kind], class) in self.faces.iter().zip(classes) {
            let tri = [a, b, c];
            let [p, q, r] = tri.map(|i| points[i as usize].map(f64::from));
            let (x, y, z) = (q[0] - p[0], q[1] - p[1], q[2] - p[2]);
            let (u, v, w) = (r[0] - p[0], r[1] - p[1], r[2] - p[2]);
            let n = [y * w - z * v, z * u - x * w, x * v - y * u];
            if n[1] <= 0. {
                // Millimetre transport can collapse a tip narrower than one
                // native coordinate step. Reject unexpected winding losses.
                ensure!(n[1] > -0.01, "inverted horizon triangle");
                continue;
            }
            let key = crate::tile_key((p[0] + q[0] + r[0]) / 3., (p[2] + q[2] + r[2]) / 3.);
            for i in tri {
                for j in 0..3 {
                    normal[i as usize][j] += n[j];
                }
            }
            tris.push((key, kind, tri, class));
        }
        ensure!(!tris.is_empty(), "empty distant terrain");
        let mut tiles = BTreeMap::<_, TileMesh>::new();
        let mut lookup = HashMap::new();
        for (key, kind, tri, class) in tris {
            let (layer, surface, color) = match kind {
                1 => (Layer::Carriageway, SurfaceKind::Asphalt, [79, 79, 80]),
                2 => (Layer::Sidewalk, SurfaceKind::Sidewalk, [169, 165, 157]),
                _ => (Layer::Ground, SurfaceKind::Grass, [135, 144, 109]),
            };
            let tile = tiles.entry(key).or_default();
            tile.layers.push(layer);
            for i in tri {
                let idx = *lookup.entry((key, kind, i, class)).or_insert_with(|| {
                    let i = i as usize;
                    let rgb = if let Some(c) = Self::shore_color(class) {
                        c
                    } else if kind == 0 {
                        match self.cover[i] {
                            10 => [87, 107, 72],
                            30 => [162, 161, 115],
                            50 => [153, 150, 141],
                            80 => [78, 116, 134],
                            _ => color,
                        }
                    } else {
                        color
                    };
                    let pos = points[i];
                    let n = normal[i];
                    let inv = n.iter().map(|c| c * c).sum::<f64>().sqrt().recip();
                    let j = tile.positions.len() as u32;
                    tile.positions.push(pos);
                    tile.normals.push(n.map(|v| (v * inv) as f32));
                    tile.colors.push(crate::mesh::rgba(rgb));
                    tile.kerb.push(-1.);
                    tile.semantics.push(VertexSemantics {
                        surface_kind: surface as u8,
                        material_id: surface as u8,
                        uv: [pos[0], -pos[2]],
                        ..Default::default()
                    });
                    j
                });
                tile.indices.push(idx);
            }
        }
        Ok(tiles)
    }
}

/// The horizon cook starts four metres inside the skirt and has its
/// next ring one metre beyond it. Sample the same triangles that draw
/// the foreground, including road cuts, for a continuous underlap.
fn join(points: &mut [[f32; 3]], origin: [f64; 3], near: impl IntoIterator<Item = [[f32; 3]; 3]>) {
    let distance = |p: [f32; 3]| (f64::from(p[0]) - origin[0]).hypot(f64::from(p[2]) - origin[2]);
    let inner = points
        .iter()
        .copied()
        .map(distance)
        .fold(f64::INFINITY, f64::min);
    if inner < 10. {
        return;
    }
    let edge = inner.round() + 4.;
    let mut tiles = BTreeMap::<_, TileMesh>::new();
    for triangle in near {
        let r = triangle.map(distance);
        if r.iter().all(|x| *x < inner - 2.) || r.iter().all(|x| *x > edge + 2.) {
            continue;
        }
        let center = triangle.map(|p| p.map(f64::from));
        let key = crate::tile_key(
            (center[0][0] + center[1][0] + center[2][0]) / 3.,
            (center[0][2] + center[1][2] + center[2][2]) / 3.,
        );
        let tile = tiles.entry(key).or_default();
        let i = tile.positions.len() as u32;
        tile.positions.extend(triangle);
        tile.indices.extend([i, i + 1, i + 2]);
        tile.layers.push(Layer::Ground);
    }
    if tiles.is_empty() {
        return;
    }
    let surfaces = tiles
        .iter()
        .map(|(&key, mesh)| (key, SurfaceTile::build(&[mesh], key)))
        .collect::<BTreeMap<_, _>>();
    let mut matched = 0;
    let mut missing = 0;
    let mut max_change = 0.0f64;
    for p in points {
        let r = distance(*p);
        if r > edge + 1.02 {
            continue;
        }
        let dx = (f64::from(p[0]) - origin[0]) / r;
        let dz = (f64::from(p[2]) - origin[2]) / r;
        let sample = |at: f64| {
            let x = origin[0] + dx * at;
            let z = origin[2] + dz * at;
            let (i, j) = crate::tile_key(x, z);
            let mut out = None;
            for a in i - 1..=i + 1 {
                for b in j - 1..=j + 1 {
                    if let Some(h) = surfaces.get(&(a, b)).and_then(|s| s.height(x, z)) {
                        out = Some(out.map_or(h, |v: f64| v.max(h)));
                    }
                }
            }
            out
        };
        let at = r.min(edge - 0.04);
        let Some((h, at)) = [0., 0.25, 0.5, 1., 2., 3.].into_iter().find_map(|d| {
            let q = at - d;
            sample(q).map(|h| (h, q))
        }) else {
            missing += 1;
            continue;
        };
        let slope = sample(at - 1.)
            .map_or(0., |before| h - before)
            .clamp(-0.75, 0.75);
        let new = h + slope * (r - at) - 0.025;
        max_change = max_change.max((new - f64::from(p[1])).abs());
        p[1] = new as f32;
        matched += 1;
    }
    println!(
        "native horizon seam: {matched} samples, {missing} missing, max adjustment {max_change:.3} m"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hillside_anchors_are_optional_and_use_the_same_metres() -> Result<()> {
        let origin = [0.; 3];
        let mut record = json!({"version":1,"origin":origin,
            "delta":[[200000,0,-4000],[1000,0,0],[-1000,1000,0]],
            "cover":[80,80,80],"faces":[[0,1,2,0]],"buildings":[],"trees":[]});
        let read = |value: &serde_json::Value| {
            Horizon::decode(serde_json::to_vec(value)?.as_slice(), origin)
        };
        assert!(read(&record)?.hillside.is_empty());
        record["hillside"] = json!([[-15000,16000,-320,14800]]);
        assert_eq!(read(&record)?.hillside, [[-15000,16000,-320,14800]]);
        record["hillside"][0][3] = json!(-1900);
        assert!(read(&record).is_err());
        Ok(())
    }

    #[test]
    fn measured_handoff_keeps_heights_and_registered_marine_color() -> Result<()> {
        let origin = [3., 4., 5.];
        let mut sample = json!({"version":1,"seam":"measured","origin":origin,
            "delta":[[200000,0,-4000],[1000,0,0],[-1000,1000,0]],
            "cover":[80,80,80],"faces":[[0,1,2,0]],"buildings":[],"trees":[]});
        let read = |value: &serde_json::Value| {
            Horizon::decode(serde_json::to_vec(value)?.as_slice(), origin)
        };
        let near = [[[202., 15., 6.], [206., 15., 6.], [202., 15., 2.]]];
        let measured = read(&sample)?.joined_tiles(near)?;
        let tile = measured.values().next().unwrap();
        assert!(tile.positions.iter().all(|p| p[1] == 0.));
        assert!(
            tile.colors
                .iter()
                .all(|&c| c == crate::mesh::rgba([78, 116, 134]))
        );
        sample.as_object_mut().unwrap().remove("seam");
        let old = read(&sample)?.joined_tiles(near)?;
        assert!(old.values().any(|t| t.positions.iter().any(|p| p[1] > 14.)));
        sample["seam"] = json!("unexpected");
        assert!(read(&sample).is_err());
        Ok(())
    }

    #[test]
    fn measured_shore_stays_on_unpaved_ground() -> Result<()> {
        let mut sample = json!({"version":1,"origin":[1.,0.,1.],
            "delta":[[0,0,0],[1000,0,0],[-1000,1000,0],[1000,0,0]],
            "cover":[30,30,30,30],"faces":[[0,1,2,0],[1,3,2,0]],"buildings":[],"trees":[],
            "shore_near":[[[[0,0],[0,1000],[1000,0]],1]],"shore_far":[[0,2]]});
        let read = |data: &serde_json::Value| {
            Horizon::decode(serde_json::to_vec(data)?.as_slice(), [1., 0., 1.])
        };
        let horizon = read(&sample)?;
        let tiles = horizon.tiles()?;
        let t = tiles.values().next().unwrap();
        assert_eq!(t.layers, [Layer::Ground, Layer::Ground]);
        let colors = t
            .indices
            .iter()
            .map(|&i| t.colors[i as usize])
            .collect::<Vec<_>>();
        assert_eq!(colors[..3], [crate::mesh::rgba([92, 111, 69]); 3]);
        assert_eq!(colors[3..], [crate::mesh::rgba([162, 161, 115]); 3]);
        sample["cover"][0] = json!(80);
        assert!(read(&sample).is_err());
        sample["cover"][0] = json!(30);
        sample["faces"][0][3] = json!(2);
        assert!(read(&sample).is_err());
        sample["faces"][0][3] = json!(1);
        assert!(read(&sample).is_err());
        sample["shore_far"] = json!([]);
        sample["shore_near"][0][1] = json!(55);
        assert!(read(&sample).is_err());
        Ok(())
    }

    #[test]
    fn adjacent_distant_faces_share_exact_positions_and_keep_their_materials() -> Result<()> {
        let sample = json!({"version":1,"origin":[3.,4.,5.],
            "delta":[[200000,0,0],[1000,0,30],[-1000,1000,0],[1000,0,30]],
            "cover":[10,10,10,10],"faces":[[0,1,2,1],[1,3,2,2]],"buildings":[],"trees":[]});
        let bytes = serde_json::to_vec(&sample)?;
        let origin = [3., 4., 5.];
        let terrain = Horizon::decode(bytes.as_slice(), origin)?;
        let tiles = terrain.tiles()?;
        let t = tiles.values().next().unwrap();
        assert_eq!(t.layers, [Layer::Carriageway, Layer::Sidewalk]);
        let pos = |i: usize| t.positions[t.indices[i] as usize];
        assert_eq!(pos(0), [203., 4., 5.]);
        assert_eq!(pos(1), pos(3));
        assert_eq!(pos(2), pos(5));
        assert!(t.normals.iter().all(|n| n[1] > 0.99));
        assert!(Horizon::decode(bytes.as_slice(), [0.; 3]).is_err());
        let mut bad = sample;
        bad["faces"][0][0] = json!(55);
        assert!(Horizon::decode(serde_json::to_vec(&bad)?.as_slice(), origin).is_err());
        Ok(())
    }
}
