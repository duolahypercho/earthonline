use super::*;

/// The axis of a paved approach and the opening it serves. Positions
/// use local east/north metres, including when the origin is far from zero.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntryApproach {
    pub at: P2,
    pub out: P2,
    pub width: f64,
    pub length: f64,
    pub kind: String,
    pub source: String,
    pub axis: Vec<P2>,
}

/// Local ENU (east, north, up) triangles cooked from the surveyed sidewalk
/// against the facade footprints that will actually be built. The sandbox
/// exporter and the native tile adapter import the very same surface.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WalkExtension {
    pub triangles: Vec<[[f64; 3]; 3]>,
    #[serde(default)]
    pub entrances: BTreeMap<String, Vec<EntryApproach>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub retained: Vec<RetainedBank>,
    /// Vertical faces are kept out of planar paving, footprint and ground queries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub access_risers: Vec<[[f64; 3]; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub access_returns: Vec<[[f64; 3]; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub access_flights: Vec<EntryFlight>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub walk_cuts: Vec<WalkCut>,
    /// Grounded island foundations follow the entrance aprons and share
    /// sidewalk collision. Preserve the first face of the distinct pour.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precast_from: Option<usize>,
}

/// A retaining-wall face can no longer remain along the old landward
/// sidewalk edge if a new apron adjoins it. A different storey at the same
/// plan coordinates must survive, as must all curbs and exposed side walls.
#[derive(Default)]
pub struct WalkClearance {
    cells: BTreeMap<(i32, i32), Vec<[[f64; 3]; 3]>>,
}
impl WalkClearance {
    pub fn cuts(&self, game: [[f32; 3]; 3], origin: [f64; 3]) -> bool {
        let v = game.map(|[x, y, z]| {
            [
                x as f64 - origin[0],
                origin[2] - z as f64,
                y as f64 - origin[1],
            ]
        });
        let low = v.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        let high = v.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
        let mut ends = ([0., 0.], [0., 0.]);
        let mut len = 0.;
        for j in 0..3 {
            let a = [v[j][0], v[j][1]];
            let b = [v[(j + 1) % 3][0], v[(j + 1) % 3][1]];
            let d = dist(a, b);
            if d > len {
                ends = (a, b);
                len = d;
            }
        }
        if len < 0.001 {
            return false;
        }
        let along = normalize(sub(ends.1, ends.0));
        let n = right_normal(along);
        let steps = (len / 0.20).ceil().max(3.) as usize;
        for i in 0..steps {
            let q = add(ends.0, scale(along, len * (i as f64 + 0.5) / steps as f64));
            for offset in [0., -0.055, 0.055, -0.18, 0.18] {
                let p = add(q, scale(n, offset));
                if let Some(faces) = self.cells.get(&(p[0].floor() as i32, p[1].floor() as i32)) {
                    for face in faces {
                        // Hide the top of a completely buried retaining strip as well
                        // as a face whose crest reaches the new pavement. Decks on
                        // another level are excluded from this ground-only cook.
                        if face.iter().all(|f| f[2] > high + 0.75)
                            || face.iter().all(|f| f[2] < low - 0.22)
                        {
                            continue;
                        }
                        if point_in_polygon(p, &face.map(|[x, y, _]| [x, y])) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

impl WalkExtension {
    pub fn clearance(&self) -> WalkClearance {
        let mut mask = WalkClearance::default();
        for &t in &self.triangles {
            let (lo, hi) = crate::geom2d::bbox(&t.map(|[x, y, _]| [x, y]));
            for i in lo[0].floor() as i32..=hi[0].floor() as i32 {
                for j in lo[1].floor() as i32..=hi[1].floor() as i32 {
                    mask.cells.entry((i, j)).or_default().push(t);
                }
            }
        }
        mask
    }
    /// Keep the source triangles intact when exporting an entire block.
    /// These batches preserve face order and form no streaming boundaries.
    pub fn export_batches(
        &self,
        origin: [f64; 3],
        stairs: &eo_data::standards::StairStandards,
    ) -> anyhow::Result<MeshWorld> {
        self.emit(origin, stairs, false)
    }

    pub fn tiles(
        &self,
        origin: [f64; 3],
        stairs: &eo_data::standards::StairStandards,
    ) -> anyhow::Result<MeshWorld> {
        self.emit(origin, stairs, true)
    }

    fn emit(
        &self,
        origin: [f64; 3],
        stairs: &eo_data::standards::StairStandards,
        streamed: bool,
    ) -> anyhow::Result<MeshWorld> {
        let mut builders: BTreeMap<_, TileBuilder> = BTreeMap::new();
        let emit_face =
            |builders: &mut BTreeMap<_, TileBuilder>, points: [[f64; 3]; 3], kind, sem| {
                let color = color_for_surface(kind);
                if streamed {
                    // A tread and the sloping apron beside it may occupy different
                    // heights at the same XY. Give both chunks their real cuts,
                    // including the vertical return between these two surfaces.
                    emit_clipped_tri_to_tiles(builders, points, color, kind, sem, None);
                } else {
                    let x = points.iter().map(|p| p[0]).sum::<f64>() / 3.;
                    let z = points.iter().map(|p| p[2]).sum::<f64>() / 3.;
                    let key = tile_key(x, z);
                    builders
                        .entry(key)
                        .or_insert_with(|| TileBuilder::new(key))
                        .push_tri(points, color, kind, sem);
                }
            };
        let kind = SurfaceKind::Sidewalk;
        let first = self.precast_from.unwrap_or(self.triangles.len());
        anyhow::ensure!(
            first <= self.triangles.len(),
            "invalid precast foundation range"
        );
        let pours = &self.triangles[first..];
        for (index, group) in [&self.triangles[..first], pours, pours]
            .into_iter()
            .enumerate()
        {
            if group.is_empty() {
                continue;
            }
            // Sharp joint between seating and bevel, smooth within each pour.
            if index > 0 {
                for builder in builders.values_mut() {
                    builder.weld.clear();
                }
            }
            let material = if index > 0 {
                pack_material_id(
                    PavingMaterial::ConcreteCommercial,
                    CurbMaterial::ConcreteCurb,
                )
            } else {
                material_id_for(kind)
            };
            for &tri in group {
                let flat = tri[0][2] == tri[1][2] && tri[1][2] == tri[2][2];
                if (index == 1 && !flat) || (index == 2 && flat) {
                    continue;
                }
                let points = tri.map(|[x, y, z]| [origin[0] + x, origin[1] + z, origin[2] - y]);
                let sem = points.map(|[x, _, z]| VertexSemantics {
                    surface_kind: kind as u8,
                    material_id: material,
                    uv: [x as f32, z as f32],
                    flags: sem_flags::NO_PARK_ZONE,
                    ..VertexSemantics::default()
                });
                emit_face(&mut builders, points, kind, sem);
            }
        }
        for (faces, kind, flags) in [
            (
                &self.access_risers,
                SurfaceKind::CurbFace,
                sem_flags::STAIR_RISER,
            ),
            (
                &self.access_returns,
                SurfaceKind::RetainingWall,
                sem_flags::NO_PARK_ZONE,
            ),
        ] {
            for &tri in faces {
                let points = tri.map(|[x, y, z]| [origin[0] + x, origin[1] + z, origin[2] - y]);
                let bounds = |d: usize| {
                    points
                        .iter()
                        .map(|p| p[d])
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
                            (a.min(x), b.max(x))
                        })
                };
                let (x0, x1) = bounds(0);
                let (y0, y1) = bounds(1);
                let (z0, z1) = bounds(2);
                let width = (x1 - x0).hypot(z1 - z0);
                if width < 1e-5 || y1 - y0 < 1e-5 {
                    continue;
                }
                let sem = points.map(|[x, y, z]| {
                    let u = if x1 - x0 >= z1 - z0 {
                        (x - x0) / (x1 - x0)
                    } else {
                        (z - z0) / (z1 - z0)
                    };
                    let rise = (y - y0) as f32;
                    VertexSemantics {
                        surface_kind: kind as u8,
                        material_id: material_id_for(kind),
                        lane_id: if flags == sem_flags::STAIR_RISER {
                            (((y1 - y0) * 100.).round().clamp(0., 63.) as u16) << 10
                        } else {
                            0
                        },
                        uv: [(u * width) as f32, rise],
                        wheel_path_coord: u as f32,
                        stop_line_dist_m: rise,
                        flags,
                        ..VertexSemantics::default()
                    }
                });
                emit_face(&mut builders, points, kind, sem);
            }
        }
        for flight in &self.access_flights {
            flight.emit(&mut builders, origin, stairs)?;
        }
        Ok(MeshWorld {
            tiles: builders.into_iter().map(|(k, b)| (k, b.finish())).collect(),
        })
    }
}

impl MeshWorld {
    pub fn append_walk_extension(
        &mut self,
        extension: &WalkExtension,
        origin: [f64; 3],
        stairs: &eo_data::standards::StairStandards,
    ) -> anyhow::Result<()> {
        let extension_tiles = extension.tiles(origin, stairs)?;
        self.replace_walk_ground(&extension.walk_cuts, origin)?;
        let mask = extension.clearance();
        for slab in self.tiles.values_mut() {
            let mut count = 0;
            for ti in 0..slab.surface_kinds.len() {
                let kind = slab.surface_kinds[ti];
                if kind == SurfaceKind::RetainingWall {
                    let ids = [0, 1, 2].map(|k| slab.indices[3 * ti + k] as usize);
                    let sem = slab.semantics[ids[0]];
                    let curb = sem.flags & sem_flags::NO_PARK_ZONE != 0 && sem.gutter_dist_m >= 0.;
                    if !curb && mask.cuts(ids.map(|i| slab.positions[i]), origin) {
                        continue;
                    }
                }
                slab.surface_kinds[count] = kind;
                slab.indices.copy_within(3 * ti..3 * ti + 3, 3 * count);
                count += 1;
            }
            slab.indices.truncate(3 * count);
            slab.surface_kinds.truncate(count);
        }
        for (key, mut extra) in extension_tiles.tiles {
            let slab = self
                .tiles
                .entry(key)
                .or_insert_with(|| StreetscapeTileMesh {
                    key,
                    ..Default::default()
                });
            let off = slab.positions.len() as u32;
            slab.positions.append(&mut extra.positions);
            slab.colors.append(&mut extra.colors);
            slab.normals.append(&mut extra.normals);
            slab.semantics.append(&mut extra.semantics);
            slab.indices
                .extend(extra.indices.into_iter().map(|i| off + i));
            slab.surface_kinds.append(&mut extra.surface_kinds);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foundation_cap_and_bevel_have_separate_normals_and_a_concrete_finish() {
        let mut ext = WalkExtension::default();
        let a = [2., 2., 0.04];
        let b = [3., 2., 0.04];
        ext.triangles.push([a, b, [2., 3., 0.04]]);
        ext.triangles.push([b, a, [2., 1.93, 0.]]);
        ext.precast_from = Some(0);
        let rules = eo_data::standards::Rulebook::bundled("us-ca-sf")
            .unwrap()
            .stair_standards()
            .unwrap();
        let mesh = ext.tiles([1., 0., 5.], &rules).unwrap();
        let slab = mesh.tiles.values().next().unwrap();
        assert_eq!(slab.triangles(), 2);
        assert_eq!(slab.positions.len(), 6);
        assert!(slab.normals[0][1] > 0.9999 && slab.normals[3][1] < 0.95);
        for sem in &slab.semantics {
            assert_eq!(
                sem.material_id,
                pack_material_id(
                    PavingMaterial::ConcreteCommercial,
                    CurbMaterial::ConcreteCurb
                )
            );
        }
    }

    #[test]
    fn streamed_tread_and_apron_keep_both_heights_at_the_tile_cut() {
        let mut ext = WalkExtension::default();
        let p = [0., -0.019, 0.07];
        let q = [0.6, 0.31, 0.07];
        let a = [0., -0.019, 0.];
        let b = [0.6, 0.31, 0.];
        ext.triangles
            .extend([[p, q, [0.7, -0.5, 0.07]], [a, [-0.4, 0.6, 0.], b]]);
        ext.access_returns.extend([[p, a, q], [q, a, b]]);
        let st = eo_data::standards::Rulebook::bundled("us-ca-sf")
            .unwrap()
            .stair_standards()
            .unwrap();
        let origin = [10., 12., TILE_M];
        let exported = ext.export_batches(origin, &st).unwrap();
        assert_eq!(
            exported
                .tiles
                .values()
                .map(|t| t.triangles())
                .sum::<usize>(),
            4
        );
        let streamed = ext.tiles(origin, &st).unwrap();
        let mut seams = Vec::new();
        let mut area = 0.0;
        for key in [(0, 0), (0, 1)] {
            let tile = &streamed.tiles[&key];
            let mut samples = std::collections::BTreeSet::new();
            for (i, v) in tile.positions.iter().enumerate() {
                let z = v[2] as f64;
                assert!(z >= key.1 as f64 * TILE_M && z <= (key.1 + 1) as f64 * TILE_M);
                if z == TILE_M && tile.semantics[i].surface_kind == SurfaceKind::Sidewalk as u8 {
                    samples.insert(((v[0] * 1000.).round() as i32, (v[1] * 1000.).round() as i32));
                }
            }
            for ids in tile.indices.chunks_exact(3) {
                let [u, v, w] = [0, 1, 2].map(|i| tile.positions[ids[i] as usize].map(f64::from));
                area += ((v[0] - u[0]) * (w[2] - u[2]) - (w[0] - u[0]) * (v[2] - u[2])).abs() * 0.5;
            }
            assert!(samples.contains(&(10035, 12000)) && samples.contains(&(10035, 12070)));
            seams.push(samples);
        }
        assert_eq!(seams[0], seams[1]);
        let source_area: f64 = ext
            .triangles
            .iter()
            .map(|[u, v, w]| {
                ((v[0] - u[0]) * (w[1] - u[1]) - (w[0] - u[0]) * (v[1] - u[1])).abs() * 0.5
            })
            .sum();
        assert!((area - source_area).abs() < 0.00002);
    }

    #[test]
    fn vertical_access_faces_have_wall_uvs_and_separate_collision_tags() {
        let mut ext = WalkExtension::default();
        let face = [[0., 0., 0.], [1.3, 0., 0.], [1.3, 0., 0.16]];
        ext.access_risers.push(face);
        ext.access_returns
            .push([[1.3, 0., 0.16], [1.3, 0., 0.], [1.3, 0.35, 0.]]);
        let old: WalkExtension = serde_json::from_str(r#"{"triangles":[]}"#).unwrap();
        let stairs = eo_data::standards::Rulebook::bundled("us-ca-sf")
            .unwrap()
            .stair_standards()
            .unwrap();
        assert!(old.tiles([0.; 3], &stairs).unwrap().tiles.is_empty());
        let mesh = ext.tiles([10., 12., 24.], &stairs).unwrap();
        let t = mesh.tiles.values().next().unwrap();
        assert_eq!(
            t.surface_kinds,
            vec![SurfaceKind::CurbFace, SurfaceKind::RetainingWall]
        );
        for (k, ids) in t.indices.chunks_exact(3).enumerate() {
            let sem = [0, 1, 2].map(|j| t.semantics[ids[j] as usize]);
            assert!(
                sem.iter()
                    .all(|v| (v.flags & sem_flags::STAIR_RISER != 0) == (k == 0))
            );
            let [a, b, c] = sem.map(|v| v.uv);
            assert!(((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() > 0.01);
        }
        assert!(t.normals.iter().all(|v| v[1].abs() < 1e-4));
    }
}
