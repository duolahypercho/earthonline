//! Local defects for the shared render and collision mesh. Locations follow
//! 311 in profile mode. The stress preview instead samples eligible faces.
//! Shapes are modeled within the cited severity bands in both modes.
//! Keep the original perimeter, including all four neighbouring edges.
use crate::{Layer, STREET_TILE_M, TileMesh, mesh};
use std::sync::{Arc, OnceLock};

// Per kind, per near tile.
const LIMIT: usize = 8;
// The renderer stores distance across the walk in the signed normal's W.
// Keep the slope of that varying constant even across narrow bevels.
const KERB_STEP: f32 = 6.35 / 127.0;
fn packed_distance(d: f32) -> f32 {
    (d / KERB_STEP).round().min(127.) * KERB_STEP
}
struct Dimensions {
    diameter: f32,
    shallow: f32,
    deep: f32,
    pitch: f32,
    fault: f32,
}
fn dimensions() -> &'static Dimensions {
    static D: OnceLock<Dimensions> = OnceLock::new();
    D.get_or_init(|| {
        let s = eo_data::CaStandards::bundled().expect("street standards");
        let pot = |key| {
            s.metric_key("asphalt-pothole-ltpp", key)
                .expect("LTPP potholes") as f32
        };
        Dimensions {
            diameter: pot("minimumDiameter"),
            shallow: pot("moderateMin"),
            deep: pot("moderateMax"),
            pitch: s.metric("sidewalk-scoring-grid-sf").expect("SF scoring") as f32,
            fault: s.metric("sidewalk-offset-sf").expect("SF faulting") as f32,
        }
    })
}

fn hash(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

type Point = [f32; 3];
fn delta(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}

// Only uncut, nearly rectangular, planar runs. Do not bridge a junction,
// a bevel, a change of grade, or the boundary between two materials.
struct Patch {
    base: usize,
    layer: Layer,
    center: [f32; 2],
    size: [f32; 2],
    depth: f32,
    bevel: [f32; 2],
    seed: u32,
}
impl Patch {
    fn candidate(m: &TileMesh, t: usize, reported: bool) -> Option<Self> {
        let layer = m.layers[t];
        let b = m.indices[t * 3];
        if m.layers[t + 1] != layer
            || m.indices[3 * t..3 * t + 6] != [b, b + 1, b + 2, b, b + 2, b + 3]
        {
            return None;
        }
        let base = b as usize;
        let p = &m.positions[base..base + 4];
        let seed = hash(p[0][0].to_bits() ^ p[0][2].to_bits().rotate_left(13));
        let walk = layer == Layer::Sidewalk;
        // Sparse, stable selection independent of stream order and tile eviction.
        if !reported && seed % (if walk { 11 } else { 17 }) != 0 {
            return None;
        }
        let c = m.colors[base];
        let kd = &m.kerb[base..base + 4];
        if kd.iter().any(|&d| d < 0.0)
            || m.colors[base..base + 4].iter().any(|&v| v != c)
            || (!walk && [mesh::gutter_rgb(), mesh::pad_rgb()].contains(&(c & 0xffffff)))
        {
            return None;
        }
        let d = dimensions();
        let u = delta(p[1], p[0]);
        let v = delta(p[3], p[0]);
        let len = u[0].hypot(u[2]);
        let width = v[0].hypot(v[2]);
        let twist = delta(delta(p[2], p[3]), u);
        if len.min(width) < d.diameter * 4.0
            || twist[1].abs() > d.fault * 0.25
            || twist[0].hypot(twist[2]) > d.fault
            || (u[0] * v[0] + u[2] * v[2]).abs() > 0.01 * len * width
        {
            return None;
        }
        let mut target = [0.5; 2];
        let mut lift = false;
        if reported {
            use crate::profiles::Issue;
            let det = u[0] * v[2] - v[0] * u[2];
            // A position must lie on this original span, inside this exact
            // quad. Never move a misplaced report onto a neighbouring road.
            (target, lift) = m.reports.iter().find_map(|(range, r)| {
                if !range.contains(&base) || (r.kind == Issue::Pavement) == walk {
                    return None;
                }
                let (dx, dz) = (r.x - p[0][0], r.z - p[0][2]);
                let uv = [(dx * v[2] - dz * v[0]) / det, (dz * u[0] - dx * u[2]) / det];
                uv.iter()
                    .all(|&a| (0.0..1.0).contains(&a))
                    .then_some((uv, r.kind == Issue::Lifted))
            })?;
        }
        let rand = |i| (hash(seed ^ i) >> 8) as f32 / 16777216.0;
        let mut bevel = [0.; 2];
        let (center, size, depth) = if walk {
            // Same tile-local scoring grid as wr_run, invariant to tangent reversal.
            if (kd[3] - kd[0] - width).abs() > d.fault || (kd[0] - kd[1]).abs() > d.fault {
                return None;
            }
            let tile = STREET_TILE_M as f32;
            let along = (p[0][0].rem_euclid(tile) * u[0] + p[0][2].rem_euclid(tile) * u[2]) / len;
            let slab = |origin: f32, span: f32, at: f32| {
                let mid = origin + span * at;
                ((mid / d.pitch).floor().mul_add(d.pitch, d.pitch * 0.5) - origin) / span
            };
            let k = [0, 1, 2, 3].map(|j| packed_distance(kd[j]));
            let span = k[3] - k[0];
            if k[0] != k[1] || k[2] != k[3] || span < d.pitch {
                return None;
            }
            let across = k[0] + slab(k[0], span, target[1]) * span;
            let lo = ((across - d.pitch * 0.5) / KERB_STEP).floor() * KERB_STEP;
            let hi = ((across + d.pitch * 0.5) / KERB_STEP).ceil() * KERB_STEP;
            bevel = [
                1.0 - 4.0 * d.fault / d.pitch,
                1.0 - 2.0 * KERB_STEP / (hi - lo),
            ];
            (
                [slab(along, len, target[0]), ((lo + hi) * 0.5 - k[0]) / span],
                [d.pitch * 0.5 / len, (hi - lo) * 0.5 / span],
                if lift { -d.fault } else { d.fault },
            )
        } else {
            let r = d.diameter * (1.25 + rand(1) * 0.75);
            (
                if reported {
                    target
                } else {
                    [0.35 + rand(2) * 0.30, 0.26 + rand(3) * 0.48]
                },
                [r * 1.35 / len, r / width],
                d.shallow + rand(4) * (d.deep - d.shallow),
            )
        };
        for i in 0..2 {
            if center[i] - size[i] <= 0.02 || center[i] + size[i] >= 0.98 {
                return None;
            }
        }
        Some(Self {
            base,
            layer,
            center,
            size,
            depth,
            bevel,
            seed,
        })
    }

    // Sample the original diagonal, including the continuous material attributes.
    fn weights(&self, x: f32, z: f32) -> [f32; 4] {
        let u = self.center[0] + x * self.size[0];
        let v = self.center[1] + z * self.size[1];
        [1.0 - u.max(v), (u - v).max(0.0), u.min(v), (v - u).max(0.0)]
    }

    fn point(&self, m: &TileMesh, w: [f32; 4]) -> Point {
        let p = &m.positions[self.base..self.base + 4];
        std::array::from_fn(|k| p[0][k] + (1..4).map(|i| (p[i][k] - p[0][k]) * w[i]).sum::<f32>())
    }

    fn vertex(&self, m: &mut TileMesh, x: f32, z: f32, drop: f32) -> u32 {
        let w = self.weights(x, z);
        let mut p = self.point(m, w);
        p[1] -= drop * self.depth;
        let b = self.base;
        let mix = |a: [f32; 4]| (0..4).map(|i| a[i] * w[i]).sum::<f32>();
        let index = m.positions.len() as u32;
        m.positions.push(p);
        m.normals.push([0.0; 3]);
        m.kerb.push(mix(std::array::from_fn(|i| m.kerb[b + i])));
        // A small cavity tint on the actual inner wall. The scan still supplies
        // the aggregate, normal and roughness, also under changing light.
        let mut color = m.colors[b];
        if self.layer == Layer::Carriageway {
            let mut rgb = color.to_le_bytes();
            for ch in &mut rgb[..3] {
                *ch = (*ch as f32 * (1.0 - 0.36 * drop)) as u8;
            }
            color = u32::from_le_bytes(rgb);
        }
        m.colors.push(color);
        if !m.semantics.is_empty() {
            let a = [0, 1, 2, 3].map(|i| m.semantics[b + i]);
            let mut s = a[0];
            s.uv = std::array::from_fn(|j| mix(a.map(|v| v.uv[j])));
            s.wheel_path_coord = mix(a.map(|v| v.wheel_path_coord));
            s.gutter_dist_m = mix(a.map(|v| v.gutter_dist_m));
            s.stop_line_dist_m = mix(a.map(|v| v.stop_line_dist_m));
            m.semantics.push(s);
        }
        index
    }

    fn insert(&self, m: &mut TileMesh, t: usize) {
        let start = m.positions.len();
        let first = m.indices.len();
        let corners = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];
        let frame = corners.map(|[x, z]| self.vertex(m, x, z, 0.));
        stitch(
            &mut m.indices,
            [0, 1, 2, 3].map(|i| self.base as u32 + i),
            frame,
        );
        if self.layer == Layer::Sidewalk {
            // A bevel on all sides, settling at one end, still keyed in at the other.
            let [along, across] = self.bevel;
            let low = self.seed & 1 == 0;
            let [a, b, c, d] = corners.map(|[x, z]| {
                self.vertex(
                    m,
                    x * along,
                    z * across,
                    if (x < 0.) == low { 1. } else { 0.08 },
                )
            });
            stitch(&mut m.indices, frame, [a, b, c, d]);
            m.indices.extend([a, b, c, a, c, d]);
        } else {
            // Chipped lip, steep shoulder, shallow irregular basin. Keep the
            // lip inside the frame even at its longest radius.
            let rim = std::array::from_fn::<_, 12, _>(|i| {
                let angle = (i as f32 * 30.0 + 225.0).to_radians();
                let r = 0.57 + (hash(self.seed ^ (i as u32 + 21)) & 255) as f32 * (0.40 / 255.);
                [r * angle.cos(), r * angle.sin()]
            });
            let lip = rim.map(|[x, z]| self.vertex(m, x, z, 0.));
            let bed = std::array::from_fn::<_, 12, _>(|i| {
                let [x, z] = rim[i];
                let h = hash(self.seed ^ (i as u32 + 47));
                let scale = 0.60 + (h & 255) as f32 * (0.27 / 255.);
                let drop = 0.65 + ((h >> 8) & 255) as f32 * (0.27 / 255.);
                self.vertex(m, x * scale, z * scale, drop)
            });
            let center = self.vertex(m, 0., 0., 1.);
            for i in 0..4 {
                let a = frame[i];
                let b = frame[(i + 1) % 4];
                let [l, r, s, e] = [0, 1, 2, 3].map(|j| lip[(i * 3 + j) % 12]);
                // Split towards the longer spoke, so a jagged lip cannot
                // fold the outside strip back over the hole.
                let radius = |j: usize| {
                    let [x, z] = rim[3 * i + j];
                    x * x + z * z
                };
                if radius(1) >= radius(2) {
                    m.indices.extend([a, b, r, b, s, r]);
                } else {
                    m.indices.extend([a, b, s, a, s, r]);
                }
                m.indices.extend([a, r, l, b, e, s]);
            }
            stitch(&mut m.indices, lip, bed);
            for i in 0..12 {
                m.indices.extend([bed[i], bed[(i + 1) % 12], center]);
            }
        }
        // Replace the old pair. No sheet remains across the hole for a tire
        // ray to hit. Only new vertices receive new face normals.
        for face in m.indices[first..].chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|j| m.positions[face[j] as usize]);
            let (u, v) = (delta(b, a), delta(c, a));
            let n: Point = std::array::from_fn(|i| {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                u[j] * v[k] - u[k] * v[j]
            });
            let scale = n[1].signum() / n[0].hypot(n[1]).hypot(n[2]).max(f32::EPSILON);
            for &id in face {
                if id as usize >= start {
                    for (dst, src) in m.normals[id as usize].iter_mut().zip(n) {
                        *dst += src * scale;
                    }
                }
            }
        }
        for n in &mut m.normals[start..] {
            let len = n[0].hypot(n[1]).hypot(n[2]);
            for v in n {
                *v /= len;
            }
        }
        let end = m.indices.len() - 6;
        m.indices.copy_within(end.., 3 * t);
        m.indices.truncate(end);
        m.layers.resize(end / 3, self.layer);
    }
}

fn stitch<const N: usize>(indices: &mut Vec<u32>, outer: [u32; N], inner: [u32; N]) {
    for i in 0..N {
        let j = (i + 1) % N;
        indices.extend([outer[i], outer[j], inner[j], outer[i], inner[j], inner[i]]);
    }
}

/// Refine only cached near tiles. The cap also bounds collision triangle growth.
/// Unmodified paving remains shared with the base cache.
pub fn apply(tile: &mut Arc<TileMesh>, overlay: &TileMesh, ground: impl Fn(f64, f64) -> f64) {
    let reported = crate::options::sf_street_profiles();
    if reported && tile.reports.is_empty() {
        return;
    }
    let mut counts = [0; 2];
    let mut protected = Vec::new();
    for (tri, l) in tile.indices.chunks_exact(3).zip(&tile.layers) {
        if matches!(l, Layer::Marking | Layer::Ramp) {
            let p = [0, 1, 2].map(|i| tile.positions[tri[i] as usize]);
            protected.push([0, 2].map(|k| {
                (
                    p[0][k].min(p[1][k]).min(p[2][k]),
                    p[0][k].max(p[1][k]).max(p[2][k]),
                )
            }));
        }
    }
    for t in 0..tile.layers.len().saturating_sub(1) {
        let kind = match tile.layers[t] {
            Layer::Carriageway => 0,
            Layer::Sidewalk => 1,
            _ => continue,
        };
        if counts[kind] >= LIMIT {
            continue;
        }
        let Some(p) = Patch::candidate(tile, t, reported) else {
            continue;
        };
        let [x, y, z] = p.point(tile, p.weights(0., 0.));
        let radius = if kind == 0 {
            dimensions().diameter * 3.0
        } else {
            dimensions().pitch * 0.75
        };
        if protected.iter().any(|&[(a, b), (c, d)]| {
            x + radius >= a && x - radius <= b && z + radius >= c && z - radius <= d
        }) || ground(x as f64, z as f64) >= (y - p.depth.max(0.0)) as f64
            // Ground triangles are normally omitted under the paving. Skip
            // places where a fill or a bank could break through the recess.
            || overlay.indices.chunks_exact(3).any(|f| {
                let q = [0, 1, 2].map(|j|overlay.positions[f[j] as usize]);
                q.iter().any(|v| v[1] >= y-p.depth.max(0.0))
                    && !q.iter().all(|v| v[0] < x-radius)
                    && !q.iter().all(|v| v[0] > x+radius)
                    && !q.iter().all(|v| v[2] < z-radius)
                    && !q.iter().all(|v| v[2] > z+radius)
            })
        {
            continue;
        }
        p.insert(Arc::make_mut(tile), t);
        protected.push([(x - radius, x + radius), (z - radius, z + radius)]);
        counts[kind] += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sf_profiles_only_displace_the_reported_face_and_preserve_direction() {
        use crate::profiles::{Issue, Report};
        for kind in [Issue::Pavement, Issue::Lifted, Issue::Settled] {
            let mut m = TileMesh::default();
            let road = kind == Issue::Pavement;
            let layer = if road {
                Layer::Carriageway
            } else {
                Layer::Sidewalk
            };
            m.quad(
                layer,
                [[0., 1., 0.], [0., 1., 4.], [4., 1., 4.], [4., 1., 0.]],
                [[120; 3]; 4],
                None,
            );
            m.kerb = vec![0.5, 0.5, 4.5, 4.5];
            assert!(Patch::candidate(&m, 0, true).is_none());
            m.reports.push((
                4..8,
                Report {
                    kind,
                    x: 1.9,
                    z: 2.3,
                },
            ));
            assert!(Patch::candidate(&m, 0, true).is_none());
            m.reports[0].0 = 0..4;
            m.reports[0].1.x = 4.2;
            assert!(Patch::candidate(&m, 0, true).is_none());
            m.reports[0].1.x = 1.9;
            let patch = Patch::candidate(&m, 0, true).unwrap();
            let center = patch.point(&m, patch.weights(0., 0.));
            if road {
                assert!((center[0] - 1.9).abs() < 1e-5 && (center[2] - 2.3).abs() < 1e-5);
            }
            patch.insert(&mut m, 0);
            let sign = if kind == Issue::Lifted { 1. } else { -1. };
            assert!(
                m.positions
                    .iter()
                    .any(|p| (p[1] - 1.) * sign >= dimensions().fault * 0.95)
            );
            assert!(m.positions.iter().all(|p| (p[1] - 1.) * sign >= -1e-6));
        }
    }

    #[test]
    fn pavement_depth_stays_watertight_and_follows_grade() {
        for layer in [Layer::Carriageway, Layer::Sidewalk] {
            let mut checked = 0;
            for i in 0..1024 {
                let x = i as f32 * 7.0;
                let mut tile = TileMesh::default();
                tile.quad(
                    layer,
                    [
                        [x as f64, 1., 0.],
                        [x as f64, 1.4, 4.],
                        [x as f64 + 4., 1.4, 4.],
                        [x as f64 + 4., 1., 0.],
                    ],
                    [[120; 3]; 4],
                    None,
                );
                tile.kerb = vec![0.5, 0.5, 4.5, 4.5];
                tile.semantics = tile
                    .positions
                    .iter()
                    .map(|p| eo_streetscape::VertexSemantics {
                        uv: [p[0], p[2]],
                        ..Default::default()
                    })
                    .collect();
                let old = Arc::new(tile);
                let mut tile = old.clone();
                apply(&mut tile, &TileMesh::default(), |_, _| 0.);
                if tile.layers.len() == 2 {
                    continue;
                }
                checked += 1;
                assert_eq!(&tile.positions[..4], old.positions.as_slice());
                let mut area = 0.;
                let mut edges = std::collections::HashMap::new();
                for face in tile.indices.chunks_exact(3) {
                    let [a, b, c] = [0, 1, 2].map(|j| tile.positions[face[j] as usize]);
                    let (u, v) = (delta(b, a), delta(c, a));
                    let twice_area = u[2] * v[0] - u[0] * v[2];
                    assert!(
                        twice_area > 0.0,
                        "folded {layer:?} face at {x}: {a:?} {b:?} {c:?}"
                    );
                    area += twice_area * 0.5;
                    for j in 0..3 {
                        let (a, b) = (face[j], face[(j + 1) % 3]);
                        *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                    }
                }
                assert!((area - 16.).abs() < 0.001);
                for ((a, b), n) in edges {
                    assert_eq!(
                        n,
                        if b < 4 && (b == a + 1 || (a, b) == (0, 3)) {
                            1
                        } else {
                            2
                        }
                    );
                }
                assert_eq!(tile.semantics.len(), tile.positions.len());
                let mut depth = 0.0_f32;
                for (j, &[px, y, pz]) in tile.positions.iter().enumerate() {
                    let [u, v] = tile.semantics[j].uv;
                    assert!((px - u).abs() < 0.002 && (pz - v).abs() < 0.002);
                    let n = tile.normals[j];
                    assert!(n[1] > 0. && (n[0].hypot(n[1]).hypot(n[2]) - 1.).abs() < 1e-4);
                    depth = depth.max(1. + 0.1 * pz - y);
                }
                let d = dimensions();
                if layer == Layer::Sidewalk {
                    assert!((depth - d.fault).abs() < 1e-5);
                } else {
                    assert!((d.shallow..=d.deep).contains(&depth));
                }
                let mut blocked = old.clone();
                apply(&mut blocked, &TileMesh::default(), |_, _| 2.);
                assert!(Arc::ptr_eq(&blocked, &old));
                let mut protected = Arc::unwrap_or_clone(old);
                protected.indices.extend([0, 1, 2]);
                protected.layers.push(Layer::Marking);
                let mut protected = Arc::new(protected);
                apply(&mut protected, &TileMesh::default(), |_, _| 0.);
                assert_eq!(protected.layers.len(), 3);
            }
            assert!(checked > 10);
        }
    }
}
