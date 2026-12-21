//! Isolated indexed-draw and collision proof for the full neighborhood recipe.
//! The stock campus and Berlin fixture tests retain their own exact old recipe
//! counts. This test only accepts the separately pinned December 20 packages.
use super::*;
use eo_player::world::layer;

const BENCH_PIN: &str = "554833adb2006b1658f53ec713969f482fea9ddc2bb99a3eafc00262b83ac4ba";
const CANBERRA_WAYS: &[(u64, usize)] = &[
    (37526819, 10688), (37526820, 4984), (215140864, 4408), (673018080, 4570),
];
const BERLIN_WAYS: &[(u64, usize)] = &[
    (1563795583, 11308), (1563795587, 432), (1571120657, 72596),
];
const BERLIN_BENCHES: &[u64] = &[
    10196222627, 10196222628, 10196222629, 10196222631, 10196222632,
    10196222633, 10196222634, 10196222636, 10196222637, 10196222638,
    10196222639, 10196222640, 10196222641, 10196222642, 10196222643,
    10196222644, 10196222645, 10196222650, 10196222651,
];

struct Fixture {
    profile: &'static str,
    package_sha: &'static str,
    source_sha: &'static str,
    start: &'static str,
    optical_eye: &'static str,
    target: u64,
    ways: &'static [(u64, usize)],
    benches: &'static [u64],
}

const FIXTURES: [Fixture; 2] = [
    Fixture {
        profile: "canberra",
        package_sha: "2ee9e536937aa65b2747466864701f06652ce3da8f5f93f5a126fd882bbb5a81",
        source_sha: "cc3b056e9246c6b49c3b877e234ae4e309d8b9b96f321b40d2f87d18f796c57f",
        start: "-35.278,149.1186,895.999357922224",
        optical_eye: "-35.278,149.1186,806",
        target: 37526820,
        ways: CANBERRA_WAYS,
        benches: &[],
    },
    Fixture {
        profile: "berlin",
        package_sha: "5d42c9c27fe59b2f3d7ac6b798ea1ec3627396b9ed59740d7d947739c69cdb2a",
        source_sha: "b3269376308f8469e8f85a8aa146696d5abc80a400fd669ed8ee944d6b631eea",
        start: "52.52,13.4055,146.81665458333316",
        optical_eye: "52.51994,13.405,100",
        target: 1571120657,
        ways: BERLIN_WAYS,
        benches: BERLIN_BENCHES,
    },
];

fn verified_package(f: &Fixture, path: &Path) -> Result<[u8; 32]> {
    let package = Package::open(&DataPaths::discover()?.repo_root, path)?;
    let digest: String = package.revision.iter().map(|b| format!("{b:02x}")).collect();
    ensure!(digest == f.package_sha, "{} neighborhood package revision {digest}", f.profile);
    let source = package.osm.as_ref().context("missing pinned OSM recipe")?;
    assert_eq!(serde_json::to_value(source.profile)?, f.profile);
    assert_eq!(source.sha256, f.source_sha);
    assert!(source.neighborhood && source.footways);
    assert_eq!(source.furniture_sha256.as_deref(), Some(BENCH_PIN));
    let ways: HashSet<_> = f.ways.iter().map(|&(key, _)| key).collect();
    let grades = source.graded_roofs.as_ref().context("missing graded roof recipe")?;
    assert_eq!(grades.keys().copied().collect::<HashSet<_>>(), ways);
    let sites: HashSet<_> = package.site_index().map(|(_, id, _)| {
        assert_eq!(id.source.as_ref(), "osm/way");
        id.key
    }).collect();
    assert_eq!(sites, ways);
    Ok(package.revision)
}

fn check_cut(f: &Fixture, revision: [u8; 32], cut: &Cut, cook: &Cook) -> Result<()> {
    assert_eq!(cut.package_revision, Some(revision));
    let scene = &cut.scene;
    let buildings = &scene.buildings;
    let island = cut.island.as_ref().context("missing current collision island")?;
    assert_eq!(island.owner, cut.focus);
    assert!(Arc::ptr_eq(&island.ground, &cut.ground));

    // The expected rows are the current native draw spans in the archived
    // High neighborhood flight/walk captures, including surveyed furniture.
    let mut expected: Vec<_> = f.ways.iter().map(|&(key, triangles)| ("osm/way", key, triangles)).collect();
    expected.extend(f.benches.iter().map(|&key| ("osm/node", key, 512)));
    expected.sort_unstable();
    let mut spans: Vec<_> = scene.objects.iter().map(|(p, span)| {
        assert_eq!(span.len() % 3, 0);
        (p.object.source.as_ref(), p.object.key, span.len() / 3)
    }).collect();
    spans.sort_unstable();
    assert_eq!(spans, expected);
    let count: usize = expected.iter().map(|row| row.2).sum();
    assert_eq!(buildings.indices.len(), 3 * count);
    assert_eq!(buildings.uv0.len(), buildings.vertices.len());
    assert_eq!(buildings.producer_revisions.len(), expected.len());
    assert_eq!(cook.models.len(), expected.len());

    let mut solids = 0;
    let mut remote = None;
    let mut remote_contacts = 0;
    for (index, ((p, span), e)) in scene.objects.iter().zip(&cook.models).enumerate() {
        let collision = e.collision.as_ref().context("missing indexed collision producer")?;
        assert_eq!(p.object, e.placement.object);
        assert_eq!(p.resource, e.placement.resource);
        assert_eq!(eo_assets::region::generated_revision(&e.model), p.resource.revision);
        assert_eq!(buildings.producer_revisions[index], collision.producer_revision);
        assert_eq!(span.len(), e.model.indices.len());
        assert!(!collision.indices.is_empty());
        assert_eq!(collision.indices.len() % 3, 0);
        assert!(collision.indices.len() <= span.len());
        solids += collision.indices.len() / 3;

        let groups = buildings.objects.iter().zip(&buildings.primitives).filter(|(_, primitive)| {
            primitive.key.source == p.object.source && primitive.key.object == p.object.key
        });
        let mut drawn = 0usize;
        for (object, primitive) in groups {
            assert_eq!(object.lod_group as usize, index);
            let part = &e.model.parts[primitive.key.part as usize];
            assert_eq!(primitive.original_material, part.material);
            assert_eq!(object.index_count, part.index_count);
            let start = object.first_index as usize;
            let size = object.index_count as usize;
            let source = part.first_index as usize;
            assert_eq!(&buildings.indices[start..start+size], &e.model.indices[source..source+size]);
            drawn += size;
        }
        assert_eq!(drawn, span.len());

        if p.object.source.as_ref() == "osm/node" {
            assert_eq!(collision.indices.as_ref(), e.model.indices.as_slice());
            continue;
        }

        let pose = p.in_frame(scene.frame);
        let origin = DVec3::from_array(pose.translation);
        let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
        let transform = |i: u32| origin + axes * glam::Vec3::from_array(e.positions()[i as usize]).as_dvec3();
        let (triangle, top) = collision.indices.chunks_exact(3).filter_map(|t| {
            let [a,b,c] = [transform(t[0]), transform(t[1]), transform(t[2])];
            ((b-a).cross(c-a).y > 0.2).then_some((t, (a+b+c)/3.))
        }).max_by(|(_, a), (_, b)| a.y.total_cmp(&b.y)).context("no upward solid triangle")?;
        assert!(top.y > origin.y + 1.);
        // Prove that the exact collision triangle also belongs to this
        // object's current indexed GPU draw, with the same fitted positions.
        let mut draw_contact = false;
        for (object, primitive) in buildings.objects.iter().zip(&buildings.primitives) {
            if primitive.key.source != p.object.source || primitive.key.object != p.object.key { continue; }
            let start = object.first_index as usize;
            let end = start + object.index_count as usize;
            if !buildings.indices[start..end].chunks_exact(3).any(|t| t == triangle) { continue; }
            let point = |i: u32| {
                let vertex = i.checked_add_signed(object.base_vertex).unwrap() as usize;
                glam::Vec3::from_array(buildings.vertices[vertex].pos).as_dvec3()
            };
            let center = (point(triangle[0])+point(triangle[1])+point(triangle[2]))/3.;
            assert!(center.distance(top) < 0.002);
            draw_contact = true;
            break;
        }
        assert!(draw_contact, "way {} contact triangle absent from actual draw", p.object.key);
        // The detail cut extends beyond the walking island's owner disk.
        // Only for a nonresident roof, query the same committed sources
        // on a separate island. Never enlarge the live optical witness.
        let world = if island.world.is_resident(top.x, top.z) {
            &island.world
        } else {
            let probe = remote.get_or_insert_with(|| cook.walk_island(cut.ground.clone(), cut.focus));
            probe.world.load_blocking(top, 0.01);
            assert!(probe.world.is_resident(top.x, top.z));
            remote_contacts += 1;
            &probe.world
        };
        let hit = world.raycast(top + DVec3::Y*0.3, -DVec3::Y, 0.6, layer::WORLD, None)
            .context("roof absent from loaded collision tiles")?;
        assert_eq!(world.collider_kind(hit.collider), "drawn_solid_mesh");
        assert!(hit.point.distance(top) < 0.002, "way {} roof collision drift", p.object.key);
    }
    eprintln!("{} remote roof contacts on separate tiles: {remote_contacts}", f.profile);
    if !f.benches.is_empty() {
        // Same seat geometry as the existing surveyed-furniture test. This
        // checks one real reference bench in this alternate collision island.
        let bench = cook.models.iter().find(|e| {
            e.placement.object.source.as_ref() == "osm/node" && e.placement.object.key == 10196222643
        }).context("missing verified Berlin reference seat")?;
        let pose = bench.placement.in_frame(scene.frame);
        let origin = DVec3::from_array(pose.translation);
        let front = DVec3::from_array(pose.basis[2]);
        let hit = island.world.raycast(origin + DVec3::Y*0.6 + front*0.03, -DVec3::Y, 0.25, layer::WORLD, None)
            .context("Berlin seat absent from alternate collision island")?;
        assert_eq!(island.world.collider_kind(hit.collider), "drawn_solid_mesh");
        assert!((hit.point.y - origin.y - 0.453).abs() < 0.002);
    }
    // New profile collision counts are reported from the verified producer;
    // no exact aggregate was recorded in the original High captures.
    eprintln!("{} profile: {} current draw triangles, {} collision triangles, {} objects", f.profile, count, solids, spans.len());
    Ok(())
}

fn aim(f: &Fixture, scene: &Scene) -> Result<Camera> {
    let p = scene.objects.iter().find(|(p, _)| {
        p.object.source.as_ref() == "osm/way" && p.object.key == f.target
    }).context("missing optical target")?;
    let eye = DVec3::from_array(scene.frame.local(parse_pos(f.optical_eye)?.ecef()));
    let mut dir = DVec3::from_array(p.0.in_frame(scene.frame).translation) - eye;
    dir.y += (p.0.local_bounds.max[1] + p.0.local_bounds.min[1]) * 0.5;
    Ok(Camera {
        near: 0.1, far: 80_000_000.,
        ..Camera::new(eye.as_vec3(), dir.x.atan2(-dir.z) as f32,
            dir.y.atan2(dir.x.hypot(dir.z)) as f32, W as f32/H as f32)
    })
}

const CONTACT_M: f64 = 0.002;

struct Witness {
    owner: usize,
    draw_triangle: usize,
    collision_triangle: usize,
    normal: DVec3,
    point: DVec3,
}

fn intersect(eye: DVec3, dir: DVec3, [a, v1, v2]: [DVec3; 3]) -> Option<(f64, f64)> {
    let (ab, ac) = (v1 - a, v2 - a);
    let h = dir.cross(ac);
    let det = ab.dot(h);
    if det.abs() < 1e-12 { return None; }
    let offset = eye - a;
    let u = offset.dot(h) / det;
    let q = offset.cross(ab);
    let v = dir.dot(q) / det;
    let margin = u.min(v).min(1. - u - v);
    let t = ac.dot(q) / det;
    Some((t, margin))
}

// The draw ID covers only one material part. Before asking physics to
// distinguish *one* triangle, independently reject any other cooked solid
// in the entire removal ray, even a coincident face with different indices.
fn competing_solid(
    cut: &Cut, cook: &Cook, witness: &Witness, point: DVec3, dir: DVec3,
) -> Option<(usize, usize, f64)> {
    for (owner, site) in cook.models.iter().enumerate() {
        let pose = site.placement.in_frame(cut.ground.frame);
        let origin = DVec3::from_array(pose.translation);
        let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
        let positions = site.positions();
        // Match the f32 insertion boundary of Cook::walk_island.
        let vertex = |index: u32| {
            let local = glam::Vec3::from_array(positions[index as usize]).as_dvec3();
            (origin + axes * local).as_vec3().as_dvec3()
        };
        let indices = site.collision.as_deref()
            .map_or(site.model.indices.as_slice(), |c| &c.indices);
        for (row, tri) in indices.chunks_exact(3).enumerate() {
            if (owner, row) == (witness.owner, witness.collision_triangle) { continue; }
            let vertices = [0, 1, 2].map(|k| vertex(tri[k]));
            if let Some((t, margin)) = intersect(point, dir, vertices)
                && margin >= -1e-8 && (-0.1..=2. * CONTACT_M).contains(&t)
            {
                return Some((owner, row, t));
            }
        }
    }
    None
}

// Debug IDs select a material part, not a triangle. Intersect its exact
// signed-base draw at the pixel center. Exclude edges, grazing incidence,
// multiple possible winners and any closer surface of the same part.
fn indexed_witness(
    cut: &Cut, cook: &Cook, id: u32, material: u32,
    eye: DVec3, dir: DVec3, depth_m: f64,
) -> Option<Witness> {
    let b = &cut.scene.buildings;
    let o = &b.objects[id as usize];
    let p = &b.primitives[id as usize];
    assert_eq!((p.scene_id, p.resolved_material), (id, material));
    let owner = o.lod_group as usize;
    let site = &cook.models[owner];
    assert_eq!(site.placement.object.source, p.key.source);
    assert_eq!(site.placement.object.key, p.key.object);
    let first = o.first_index as usize;
    let indices = &b.indices[first..first + o.index_count as usize];
    let vertex = |i: u32| &b.vertices[i.checked_add_signed(o.base_vertex).unwrap() as usize];
    let mut winner = None;
    for (row, tri) in indices.chunks_exact(3).enumerate() {
        let [a, v1, v2] = [0, 1, 2].map(|k| glam::Vec3::from_array(vertex(tri[k]).pos).as_dvec3());
        let Some((t, margin)) = intersect(eye, dir, [a, v1, v2]) else { continue; };
        if margin < -1e-8 || t <= 0. || t > depth_m + CONTACT_M { continue; }
        let normal = (v1 - a).cross(v2 - a).normalize();
        if winner.is_some() || margin < 0.01 || normal.dot(dir).abs() < 0.1
            || (t - depth_m).abs() >= CONTACT_M
        {
            return None;
        }
        winner = Some((row, tri, normal, eye + dir * t));
    }
    let (draw_triangle, tri, normal, point) = winner?;
    let collision = site.collision.as_ref()?;
    let mut matches = collision.indices.chunks_exact(3).enumerate()
        .filter(|(_, t)| *t == tri);
    let (collision_triangle, _) = matches.next()?;
    if matches.next().is_some() { return None; }
    let pose = site.placement.in_frame(cut.scene.frame);
    let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
    let origin = DVec3::from_array(pose.translation);
    for &index in tri {
        let v = vertex(index);
        let local = glam::Vec3::from_array(site.positions()[index as usize]).as_dvec3();
        // Same final f32 positions as Cook::walk_island, including the fit.
        assert_eq!(v.pos, (origin + axes * local).as_vec3().to_array());
        assert_eq!(o.material + (v.color >> 24), material);
    }
    Some(Witness { owner, draw_triangle, collision_triangle, normal, point })
}

// A mesh handle can contain other ways and hidden parts. Re-cook the
// collision island without just this triangle. The edited descriptor is
// test-local, unpinned and never sent to rendering or a resource cache.
fn without_triangle(cut: &Cut, cook: &mut Cook, w: &Witness) -> WalkIsland {
    let model = &mut cook.models[w.owner];
    let original = model.collision.take().unwrap();
    let mut indices = original.indices.to_vec();
    let k = 3 * w.collision_triangle;
    indices.drain(k..k + 3);
    assert_eq!(indices.len() + 3, original.indices.len());
    model.collision = Some(Arc::new(eo_assets::region::GeneratedCollision {
        indices: indices.into_boxed_slice(),
        origin: original.origin,
        producer_revision: [0; 32],
        kit_paint: original.kit_paint.clone(),
    }));
    let negative = cook.walk_island(cut.ground.clone(), cut.focus);
    cook.models[w.owner].collision = Some(original);
    negative
}

fn visible_contact(f: &Fixture, frame: &FrameReadback, bare: &FrameReadback,
    cut: &Cut, bare_cut: &Cut, camera: &Camera, authored: &AuthoredSet,
    cook: &mut Cook,
) -> Result<()> {
    // Keep the stock pixel bounds, IDs, materials, reverse depth and
    // color thresholds. Also insist on optical coverage of the named way.
    verify_pixels(f.profile, frame, bare, &cut.scene, camera, authored);
    let b = &cut.scene.buildings;
    let mut target_materials = HashSet::new();
    let mut eligible = Vec::new();
    let mut opaque = 0usize;
    let mut both_changed = 0;
    let rgb = |word: u64| [word as u16, (word >> 16) as u16, (word >> 32) as u16];
    for (i, &(id, material)) in frame.ids.iter().enumerate() {
        if id == u32::MAX { continue; }
        let p = &b.primitives[id as usize];
        if p.key.source.as_ref() != "osm/way" || p.key.object != f.target { continue; }
        let current = rgb(frame.hdr[i]);
        let terrain = rgb(bare.hdr[i]);
        assert!(current.into_iter().chain(terrain).all(|v| v & 0x7c00 != 0x7c00));
        let changed = current != terrain
            && (0..3).any(|c| frame.rgba[i*4+c].abs_diff(bare.rgba[i*4+c]) > 8);
        if changed { both_changed += 1; }
        target_materials.insert(material);
        if authored.materials.gpu[material as usize].flags & F_GLASS == 0 {
            opaque += 1;
            if changed && frame.depth[i] > bare.depth[i] { eligible.push(i); }
        }
    }
    assert!(target_materials.len() >= 2 && both_changed > 100 && opaque > 100,
        "{} target {} lacks genuine optical coverage: materials={} changed={} opaque={}",
        f.profile, f.target, target_materials.len(), both_changed, opaque);

    // Every candidate has the named opaque owner, changed HDR and display
    // values, and wins strictly over the terrain-only depth at this pixel.
    ensure!(!eligible.is_empty(), "no changed opaque target samples");
    let island = cut.island.as_ref().context("missing current collision island")?;
    let bare_island = bare_cut.island.as_ref().context("missing package-off collision island")?;
    assert_eq!(bare_cut.focus, cut.focus);
    let eye = camera.eye.as_dvec3().to_array();
    assert!(cut.scene.frame.world(eye).distance(bare_cut.scene.frame.world(eye)) < 0.001);
    let forward = camera.forward().as_dvec3();
    let rotated = DVec3::from_array(cut.scene.frame.rotate_into(bare_cut.scene.frame, forward.to_array()));
    assert!(rotated.distance(forward) < 1e-5);
    let inv = camera.view_proj_rel().inverse();
    let stride = eligible.len().div_ceil(128);
    let mut contact = None;
    let mut visited = [0usize; 4];
    for &i in eligible.iter().step_by(stride) {
        visited[0] += 1;
        let x = (i as u32 % W) as f32 + 0.5;
        let y = (i as u32 / W) as f32 + 0.5;
        let (id, material) = frame.ids[i];
        // Compare raw depths for ownership above. For a contact in metres
        // remove the same clip bias that sorted this exact Kit draw.
        let raw = frame.depth[i];
        let depth = b.objects[id as usize].kit_camera_depth(raw, frame.z_stabilize)
            .context("no physical camera depth for registered Kit winner")?;
        let unproject = |z| inv.project_point3(glam::vec3(2.*x/W as f32-1., 1.-2.*y/H as f32, z));
        let local = unproject(depth);
        let origin = camera.eye.as_dvec3();
        let point = origin + local.as_dvec3();
        let dir = local.as_dvec3().normalize();
        if !point.is_finite() || !dir.is_finite() { continue; }
        if !island.world.is_resident(point.x, point.z) { continue; }
        visited[1] += 1;
        let Some(w) = indexed_witness(cut, cook, id, material, origin, dir, local.as_dvec3().length())
            else { continue; };
        visited[2] += 1;
        if let Some((owner, row, offset)) = competing_solid(cut, cook, &w, point, dir) {
            eprintln!("{} draw {id} pixel {x},{y} solid {}/{} overlaps {owner}/{row} at {offset:.6}m",
                f.profile, w.owner, w.collision_triangle);
            continue;
        }
        if let Some(hit) = island.world.raycast(point - dir*0.1, dir, 0.2, layer::WORLD, None)
            && island.world.collider_kind(hit.collider) == "drawn_solid_mesh"
            && hit.point.distance(point) < CONTACT_M
            && hit.point.distance(w.point) < CONTACT_M
            && hit.normal.dot(w.normal).abs() > 0.999
        {
            visited[3] += 1;
            // The terrain-only arm comes from the identical geographic
            // start and a separate committed cut. Convert the witness to its
            // local frame independently before checking its physical world.
            let bare_point = DVec3::from_array(bare_cut.scene.frame.local(cut.scene.frame.world(point.to_array())));
            let bare_dir = DVec3::from_array(cut.scene.frame.rotate_into(bare_cut.scene.frame, dir.to_array()));
            if !bare_island.world.is_resident(bare_point.x, bare_point.z) { continue; }
            assert!(bare_island.world.raycast(bare_point - bare_dir*0.1, bare_dir, 0.2, layer::WORLD, None).is_none());
            // Same ray until just beyond the accepted depth interval. More
            // distant interior geometry is allowed behind the removed face.
            let negative = without_triangle(cut, cook, &w);
            assert_eq!(negative.owner, island.owner);
            assert!(Arc::ptr_eq(&negative.ground, &island.ground));
            assert!(negative.world.is_resident(point.x, point.z));
            let before = &island.world.stats;
            let after = &negative.world.stats;
            assert_eq!(before.tiles_inserted, after.tiles_inserted);
            assert_eq!(before.tiles_resident, after.tiles_resident);
            // The same face can be present in several tiles, once in each.
            assert!(after.solid_triangles_inserted > 0);
            let removed = before.solid_triangles_inserted.checked_sub(after.solid_triangles_inserted)
                .context("removing one triangle increased collision geometry")?;
            assert!((1..=before.tiles_inserted).contains(&removed));
            assert!(negative.world.raycast(point - dir*0.1, dir, 0.1 + 2.*CONTACT_M, layer::WORLD, None).is_none(),
                "another collider can explain the optical contact for {} draw {id}", f.target);
            let biased_error = hit.point.distance(origin + unproject(raw).as_dvec3());
            eprintln!("stabilized={} D32={raw:e} physical={depth:e} uncorrected error={biased_error:.6}m",
                frame.z_stabilize);
            contact = Some((i, hit.point.distance(point), w));
            break;
        }
    }
    eprintln!("{} opaque eligible {} sampled/resident/indexed/contact {visited:?}", f.profile, eligible.len());
    let (i, error, w) = contact.context("no unique changed opaque target triangle with physical contact")?;
    let (id, material) = frame.ids[i];
    eprintln!("{} way {} pixel {},{} draw {id} part {} material {material} draw triangle {} collision triangle {} changed RGB/HDR samples={both_changed} contact error={error:.6}m removed triangle missed",
        f.profile, f.target, i%W as usize, i/W as usize, b.primitives[id as usize].key.part,
        w.draw_triangle, w.collision_triangle);
    Ok(())
}

fn indexed_hashes(scene: &Scene) -> [[u8; 32]; 3] {
    let b = &scene.buildings;
    [
        eo_data::tables::sha256(bytemuck::cast_slice(&b.vertices)),
        eo_data::tables::sha256(bytemuck::cast_slice(&b.indices)),
        eo_data::tables::sha256(bytemuck::cast_slice(&b.uv0)),
    ]
}

#[test]
fn planet_neighborhood_registered_regions_gpu() -> Result<()> {
    let (campus, berlin) = match (
        std::env::var_os("EO_PLANET_NEIGHBORHOOD_CANBERRA"),
        std::env::var_os("EO_PLANET_NEIGHBORHOOD_BERLIN"),
    ) {
        (None, None) => {
            eprintln!("SKIP optional pinned neighborhood pair absent");
            return Ok(());
        }
        (Some(a), Some(b)) => (PathBuf::from(a), PathBuf::from(b)),
        _ => anyhow::bail!("set both neighborhood package paths"),
    };
    require_serial_gpu_case(true)?;
    let revisions = [
        verified_package(&FIXTURES[0], &campus)?,
        verified_package(&FIXTURES[1], &berlin)?,
    ];
    let grid = tests::grid();
    let lib = KitLibrary::load()?;
    let (set, authored) = registry(&grid, &lib)?;
    let paths = DataPaths::discover()?;
    let terrain = Arc::new(eo_farshore::planet::terrain(&paths, None)?);
    let gpu = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&gpu), None, gpu)?;
    let mut renderer = registered_renderer(&ctx, &lib, &authored, true)?;

    for ((f, path), revision) in FIXTURES.iter().zip([campus, berlin]).zip(revisions) {
        let mut options = tests::region_options(&path, false, f.start)?;
        // Keep the pinned neighborhood furniture and measured ground. This
        // diagnostic uses the ordinary indexed raster draw and no RT history.
        options.furniture = true;
        options.footways = true;
        options.surface_detail = true;
        let start = options.start.context("missing regional start")?;
        let mut cook = Cook::new(&options, Some(terrain.clone()))?;
        cook.palette = Some((set.clone(), authored.clone()));
        let cut = cook.cook(start, None, true)?;
        check_cut(f, revision, &cut, &cook)?;
        let camera = aim(f, &cut.scene)?;
        let hashes = indexed_hashes(&cut.scene);
        let keys = |scene: &Scene| scene.buildings.primitives.iter().map(|p| {
            (p.key.clone(), p.revision, p.original_material, p.resolved_material)
        }).collect::<Vec<_>>();
        let expected = keys(&cut.scene);

        let mut off = tests::region_options(&path, true, f.start)?;
        off.surface_detail = true;
        let bare_cut = Cook::new(&off, Some(terrain.clone()))?.cook(start, None, true)?;
        assert!(bare_cut.scene.objects.is_empty() && bare_cut.package_revision.is_none());
        assert_eq!(cut.scene.triangles() - bare_cut.scene.triangles(), cut.scene.buildings.indices.len()/3);
        let bare = capture(&ctx, &mut renderer, &bare_cut.scene, &camera, &format!("neighborhood-{}-terrain", f.profile))?;
        assert!(bare.ids.iter().all(|&id| id == (u32::MAX, u32::MAX)));
        let on = capture(&ctx, &mut renderer, &cut.scene, &camera, &format!("neighborhood-{}-draw", f.profile))?;
        visible_contact(f, &on, &bare, &cut, &bare_cut, &camera, &authored, &mut cook)?;

        let retired = Arc::downgrade(&cut.scene);
        let old_frame = cut.scene.frame;
        drop(cut);
        let pole = GeoPos::new(89.9999, 0., 60.).unwrap();
        let away = cook.build(pole, Some(old_frame))?;
        assert!(away.scene.objects.is_empty() && cook.models.is_empty() && away.island.is_none());
        let polar_camera = Camera {
            near: 0.1, far: 80_000_000.,
            ..Camera::new(DVec3::from_array(away.scene.frame.local(pole.ecef())).as_vec3(),
                0., -0.5, W as f32/H as f32)
        };
        let evicted = capture(&ctx, &mut renderer, &away.scene, &polar_camera, &format!("neighborhood-{}-evicted", f.profile))?;
        assert!(evicted.ids.iter().all(|&id| id == (u32::MAX, u32::MAX)));
        assert!(retired.upgrade().is_none());

        let back = cook.cook(start, Some(away.scene.frame), true)?;
        check_cut(f, revision, &back, &cook)?;
        assert_eq!(indexed_hashes(&back.scene), hashes);
        assert_eq!(keys(&back.scene), expected);
        let again = capture(&ctx, &mut renderer, &back.scene, &camera, &format!("neighborhood-{}-return", f.profile))?;
        assert!(on.ids == again.ids, "{} re-entry changed material or object IDs", f.profile);
        for (i, &(id, _)) in on.ids.iter().enumerate() {
            if id != u32::MAX { assert_eq!(on.depth[i], again.depth[i]); }
        }
        visible_contact(f, &again, &bare, &back, &bare_cut, &camera, &authored, &mut cook)?;
        renderer.set_planet(&ctx, None, false);
        assert!(renderer.planet_scene().is_none());
    }
    Ok(())
}
