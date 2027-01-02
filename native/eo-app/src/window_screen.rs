//! A fixed exterior screen occupies a measured pane, leaving the glass,
//! its optics, the frame and the building's collision shell unchanged.
//! Installed screens join the initial scene before any camera pages cook.
use eo_assets::{kit::KitLibrary, material_record::Value};
use eo_data::scoped::Layer;
use eo_render::{
    authored::{F_BLEND, F_GLASS, MaterialTable, Uv0HeroLibrary, Uv0HeroStats, pack_uv0_f16},
    scene::{LOD_ALWAYS, ObjectKind, Scene},
};
use glam::{DVec3, Mat3, Vec3};
use std::{collections::BTreeSet, ops::Range};

pub const PREFIX: &str = "screen/perforated-metal/";
pub const SETTING: &str = "window/screen.install";
const MESH: &str = "perforated-metal";
const GAP: f64 = 0.012; // m outside the glass, under the lip of the frame
const EPS: f64 = 0.002; // m, includes f32 rounding of city vertices

#[derive(Clone, Debug)]
pub struct Pane {
    pub object: String,
    pub glass: usize,
    pub center: Vec3,
    pub normal: Vec3,
    pub size: [f32; 2],
    pub row: Option<usize>,
    pub unavailable: Option<&'static str>,
}

#[derive(Clone, Copy)]
struct Face {
    center: DVec3,
    normal: DVec3,
    width: f64,
    height: f64,
}

// Require two consistently wound triangles sharing the rectangle's
// diagonal. Never span mullions with a material's aggregate bounds.
fn face(points: [DVec3; 6]) -> Option<Face> {
    if !points.iter().all(|p| p.is_finite()) {
        return None;
    }
    let [a, b, c, d, e, f] = points;
    let n = (b - a).cross(c - a);
    let m = (e - d).cross(f - d);
    let normal = n.try_normalize()?;
    if normal.y.abs() > 0.001 || normal.dot(m.try_normalize()?) < 0.99999 {
        return None;
    }
    let mut corners = vec![a, b, c];
    let mut shared = vec![];
    for v in [d, e, f] {
        if [a, b, c].contains(&v) {
            shared.push(v);
        } else {
            corners.push(v);
        }
    }
    if corners.len() != 4 || shared.len() != 2 {
        return None;
    }
    let center = (shared[0] + shared[1]) * 0.5;
    let across = DVec3::Y.cross(normal).try_normalize()?;
    let normal = across.cross(DVec3::Y);
    let diagonal = shared[1] - shared[0];
    let width = across.dot(diagonal).abs();
    let height = diagonal.y.abs();
    if !(0.2..=12.).contains(&width) || !(0.2..=12.).contains(&height) {
        return None;
    }
    let mut seen = 0;
    for v in corners {
        let p = v - center;
        let x = across.dot(p);
        if normal.dot(p).abs() > EPS
            || (x.abs() - width * 0.5).abs() > EPS
            || (p.y.abs() - height * 0.5).abs() > EPS
        {
            return None;
        }
        seen |= 1 << (usize::from(x > 0.) + 2 * usize::from(p.y > 0.));
    }
    (seen == 15).then_some(Face {
        center,
        normal,
        width,
        height,
    })
}

impl Face {
    fn opposite(self, other: &Self) -> bool {
        let delta = self.center - other.center;
        let depth = delta.dot(self.normal);
        other.normal.dot(self.normal) < -0.99999
            && (0.003..=0.05).contains(&depth)
            && (delta - depth * self.normal).length() <= EPS
            && (self.width - other.width).abs() <= EPS
            && (self.height - other.height).abs() <= EPS
    }
}

/// Restrict discovery to the authored shell. Movable parts, streamed
/// slots, furnishings and replacement LODs cannot host fixed attachments.
struct Shell<'a> {
    id: &'a str,
    rows: Range<usize>,
    base: usize,
    perimeter: [DVec3; 4],
    moving: Vec<Range<u32>>,
}

impl Face {
    // Reject internal partitions, display cabinets, inward faces and
    // frames extending past a wall. The shell may be rotated or skewed.
    fn exterior(&self, perimeter: &[DVec3; 4]) -> bool {
        const RECESS: f64 = 0.35;
        let center = perimeter.iter().copied().sum::<DVec3>() * 0.25;
        if self.normal.dot(self.center - center) <= 0. {
            return false;
        }
        perimeter.iter().enumerate().any(|(i, a)| {
            let edge = perimeter[(i + 1) % 4] - *a;
            let Some(along) = edge.try_normalize() else {
                return false;
            };
            let to = self.center - *a;
            let offset = along.dot(to);
            self.normal.dot(along).abs() < 0.002
                && self.normal.dot(to).abs() <= RECESS
                && offset >= self.width * 0.5 - EPS
                && offset <= edge.length() - self.width * 0.5 + EPS
        })
    }
}

pub fn market(
    site: &crate::supermarket::VenueLayout,
    h: crate::supermarket::SupermarketSceneHandles,
    scene: &Scene,
    table: &MaterialTable,
) -> Vec<Pane> {
    let shell = Shell {
        id: &site.building_id,
        rows: h.objects.0..h.objects.1,
        base: h.shell_vertex_base,
        perimeter: site
            .footprint_xz
            .map(|p| DVec3::new(p[0], site.floor_y, p[1])),
        moving: h.door_vertex_ranges().to_vec(),
    };
    openings(shell, scene, table, |p| site.world_to_local(p))
}

pub fn house(
    home: &crate::house::House,
    rows: Range<usize>,
    base: usize,
    scene: &Scene,
    table: &MaterialTable,
) -> Vec<Pane> {
    let (lo, hi) = home.room_bounds_units();
    let inverse = home.parcel_to_world().inverse();
    let shell = Shell {
        id: crate::house::ID,
        rows,
        base,
        perimeter: [(lo.x, lo.z), (lo.x, hi.z), (hi.x, hi.z), (hi.x, lo.z)]
            .map(|(x, z)| home.point(x as f64, 0., z as f64)),
        moving: crate::house::Door::vertex_ranges(home, base)
            .map(|(_, r)| r)
            .collect(),
    };
    openings(shell, scene, table, |p| {
        let mut local = inverse.transform_point3(p.as_vec3()).as_dvec3();
        local.y = p.y - home.point(0., 0., 0.).y;
        local
    })
}

fn openings(
    shell: Shell<'_>,
    scene: &Scene,
    table: &MaterialTable,
    local: impl Fn(DVec3) -> DVec3,
) -> Vec<Pane> {
    let mut panes = Vec::new();
    if shell.id.trim().is_empty() || shell.perimeter.iter().any(|p| !p.is_finite()) {
        return panes;
    }
    for glass in shell.rows {
        let Some(o) = scene.objects.get(glass) else {
            continue;
        };
        if o.object_kind() != ObjectKind::Model as u32
            || o.copy != 0
            || o.index_count % 6 != 0
            || o.lod_role != LOD_ALWAYS
            || usize::try_from(o.base_vertex).ok() != Some(shell.base)
            || !table
                .gpu
                .get(o.material as usize)
                .is_some_and(|m| m.flags & (F_GLASS | F_BLEND) == (F_GLASS | F_BLEND))
        {
            continue;
        }
        let Some(end) = o.first_index.checked_add(o.index_count) else {
            continue;
        };
        let Some(indices) = scene.indices.get(o.first_index as usize..end as usize) else {
            continue;
        };
        let faces: Vec<_> = indices
            .chunks_exact(6)
            .filter_map(|raw| {
                let mut points = [DVec3::ZERO; 6];
                for (&index, p) in raw.iter().zip(&mut points) {
                    let i = index.checked_add_signed(o.base_vertex)?;
                    if shell.moving.iter().any(|r| r.contains(&i)) {
                        return None;
                    }
                    *p = Vec3::from(scene.vertices.get(i as usize)?.pos).as_dvec3();
                }
                face(points)
            })
            .collect();
        for front in &faces {
            if !front.exterior(&shell.perimeter) {
                continue;
            }
            let mut matches = faces.iter().filter(|back| front.opposite(back));
            let Some(back) = matches.next() else { continue };
            if matches.next().is_some() || faces.iter().filter(|f| back.opposite(f)).count() != 1 {
                continue;
            }
            let p = local(front.center);
            if !p.is_finite() || p.y <= front.height * 0.5 + GAP {
                continue;
            }
            // Building-local centimetres survive scene reordering and a
            // different ground elevation. Refuse duplicate keys below.
            let [x, y, z] = p
                .to_array()
                .map(|v| ((v * 1000.).round() as i64).div_euclid(10));
            panes.push(Pane {
                object: format!("{PREFIX}{}/{x}-{y}-{z}", shell.id),
                center: (front.center + GAP * front.normal).as_vec3(),
                normal: front.normal.as_vec3(),
                glass,
                size: [front.width as f32, front.height as f32],
                row: None,
                unavailable: None,
            });
        }
    }
    panes.sort_by(|a, b| a.object.cmp(&b.object));
    let ambiguous: BTreeSet<_> = panes
        .windows(2)
        .filter(|p| p[0].object == p[1].object)
        .map(|p| p[0].object.clone())
        .collect();
    panes.retain(|p| !ambiguous.contains(&p.object));
    panes
}

pub fn selected(layer: Option<&Layer>) -> BTreeSet<String> {
    layer
        .into_iter()
        .flat_map(|l| &l.at)
        .filter(|(_, edits)| edits.values.get(SETTING) == Some(&Value::Flag(true)))
        .filter_map(|(scope, _)| scope.strip_prefix("object/"))
        .filter(|id| id.starts_with(PREFIX))
        .map(str::to_owned)
        .collect()
}

pub fn cook(kit: &KitLibrary, table: &mut MaterialTable) -> anyhow::Result<(Uv0HeroLibrary, f32)> {
    let (mesh, tile) = eo_assets::kit::perforated_screen(kit)?;
    let mut library = Uv0HeroLibrary::new("screen/");
    let sheet = library.insert_mesh(MESH, mesh, true, table);
    for &id in &sheet.materials {
        anyhow::ensure!(
            table.gpu[id as usize].mark_perforated_sheet(),
            "perforated sheet requires a direct UV0 mask"
        );
    }
    Ok((library, tile))
}

// Hash the installed two-sided draw after UV scaling and layer rebasing.
// Local indices and their packed world vertices are independent of the
// scene's arena addresses. The texture cook already hashed the actual maps.
fn screen_source(
    row: usize,
    scene: &Scene,
    table: &MaterialTable,
    library: &Uv0HeroLibrary,
) -> Option<serde_json::Value> {
    let object = scene.objects.get(row)?;
    let material = table.gpu.get(object.material as usize)?;
    if library.get(MESH)?.materials.as_slice() != [object.material]
        || material.layer < 0
        || object.index_count == 0
    {
        return None;
    }
    let end = object.first_index.checked_add(object.index_count)?;
    let indices = scene
        .indices
        .get(object.first_index as usize..end as usize)?;
    let mut bytes = b"screen-uv0-v1".to_vec();
    bytes.extend_from_slice(&object.kind.to_le_bytes());
    bytes.extend_from_slice(&object.index_count.to_le_bytes());
    bytes.extend_from_slice(bytemuck::cast_slice(indices));
    for &index in indices {
        let at = index.checked_add_signed(object.base_vertex)?;
        bytes.extend_from_slice(bytemuck::bytes_of(scene.vertices.get(at as usize)?));
    }
    bytes.extend_from_slice(bytemuck::bytes_of(material));
    bytes.extend_from_slice(library.texture_content_key(object.material)?.as_bytes());
    Some(serde_json::json!({
        "sha256": eo_assets::glb::sha256_hex(&bytes), "layer": material.layer,
        "scope": "Installed screen geometry, packed UVs, material and cooked maps only."
    }))
}

fn receipt(
    pane: &Pane,
    selected: bool,
    scene: &Scene,
    table: &MaterialTable,
    library: Option<&Uv0HeroLibrary>,
) -> serde_json::Value {
    let source = pane
        .row
        .and_then(|row| screen_source(row, scene, table, library?));
    let unavailable = pane
        .unavailable
        .or_else(|| (selected && source.is_none()).then_some("Screen source identity unavailable"));
    serde_json::json!({
        "object": pane.object, "glass": pane.glass, "row": pane.row,
        "selected": selected, "unavailable": unavailable, "screen_source": source,
        "center": pane.center.to_array(), "normal": pane.normal.to_array(), "size": pane.size,
    })
}

pub fn install(
    scene: &mut Scene,
    table: &MaterialTable,
    panes: &mut [Pane],
    mut selected: BTreeSet<String>,
    mesh: Option<(&Uv0HeroLibrary, f32)>,
    supported: bool,
) {
    let mut stats = Uv0HeroStats::default();
    let report = crate::last_switch("cluster-view") == Some(true);
    let mut append = |scene: &mut Scene, pane: &mut Pane| {
        let Some((library, tile)) = mesh.filter(|_| supported) else {
            pane.unavailable
                .get_or_insert("Screen material unavailable");
            return;
        };
        let [w, h] = pane.size;
        let n = pane.normal;
        let frame = Mat3::from_cols(Vec3::Y.cross(n) * w, Vec3::Y * h, n);
        let first = scene.vertices.len();
        let row = scene.objects.len();
        let indices = scene.indices.len();
        if !library.append_instance_transform(
            scene,
            table,
            MESH,
            frame,
            pane.center,
            ObjectKind::Model,
            &mut stats,
        ) {
            pane.unavailable = Some("Screen geometry unavailable");
            return;
        }
        // Retain one shared tile at the authored physical pitch across all
        // pane sizes, including the reverse face generated by the importer.
        let asset = library.get(MESH).unwrap();
        for (v, uv) in scene.vertices[first..]
            .iter_mut()
            .zip(asset.mesh.uvs.iter().cycle())
        {
            v.color = pack_uv0_f16([uv[0] * w / tile, uv[1] * h / tile]);
        }
        pane.row = Some(row);
        scene.stats.objects += scene.objects.len() - row;
        scene.stats.vertices += scene.vertices.len() - first;
        scene.stats.indices += scene.indices.len() - indices;
        scene.stats.triangles += ((scene.indices.len() - indices) / 3) as u64;
    };
    for pane in panes {
        if !supported {
            pane.unavailable = Some("Requires UV0 maps and the kit texture array");
        }
        let requested = selected.remove(&pane.object);
        if requested {
            append(scene, pane);
        }
        // Ordinary cameras can skip the whole cluster cook. Record the
        // measured glass separately from the camera's later admission.
        if report {
            let record = receipt(pane, requested, scene, table, mesh.map(|(lib, _)| lib));
            eprintln!("startup: window pane {record}");
        }
    }
    for id in selected {
        eprintln!("window screen: no unambiguous static pane for {id}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supermarket::{ID, Supermarket};
    use eo_render::cluster_geometry::submission::{camera_cutout, exact_cutout_source};

    #[test]
    fn window_screen_rejects_bad_frames_and_internal_partitions() {
        let a = DVec3::new(1., 1., 0.);
        let b = a + DVec3::X;
        let c = b + DVec3::Y;
        let d = a + DVec3::Y;
        let quad = [a, b, c, a, c, d];
        let front = face(quad).unwrap();
        let perimeter = [
            DVec3::ZERO,
            3. * DVec3::X,
            DVec3::new(3., 0., -3.),
            -3. * DVec3::Z,
        ];
        assert!(front.exterior(&perimeter));
        let interior = face(quad.map(|p| p - DVec3::Z)).unwrap();
        assert!(!interior.exterior(&perimeter));
        assert!(!front.opposite(&interior));
        let reverse = [a, c, b, a, d, c];
        let back = face(reverse.map(|p| p - DVec3::Z * 0.02)).unwrap();
        assert!(front.opposite(&back));
        assert!(!back.exterior(&perimeter));
        assert!(!front.opposite(&face(reverse).unwrap()));
        assert!(face([a, b, c, a, d, c]).is_none());
        assert!(face([a, b, c, a, c, d + DVec3::X * 0.1]).is_none());
        assert!(face([a, b, c, a, c, DVec3::NAN]).is_none());
        assert!(face(quad.map(|p| DVec3::new(p.x, 1., p.y))).is_none());
    }

    #[test]
    fn window_screen_cooked_identity_tracks_mask_content_after_upload() -> anyhow::Result<()> {
        let mut table = MaterialTable::new();
        let (mut library, _) = cook(&KitLibrary::load()?, &mut table)?;
        let original = library.get(MESH).unwrap();
        let id = original.materials[0];
        let mut changed = original.mesh.clone();
        changed.materials[0].albedo.as_mut().unwrap().rgba[3] ^= 255;
        let other = library
            .insert_mesh("changed", changed, true, &mut table)
            .materials[0];
        let key = library.texture_content_key(id).unwrap().to_owned();
        assert_ne!(library.texture_content_key(other).unwrap(), key);
        assert_eq!(library.take_texture_maps().len(), 2);
        library.bind_texture_layers(&mut table, 17);
        assert_eq!(library.texture_content_key(id), Some(key.as_str()));
        assert!(library.texture_content_key(u32::MAX).is_none());
        Ok(())
    }

    #[test]
    fn window_screen_installs_only_the_requested_fixed_pane_and_keeps_glass() -> anyhow::Result<()>
    {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let kit = KitLibrary::load()?;
        let mut table = MaterialTable::new();
        // The surveyed footprint exercises both the skewed wall and city-scale rounding.
        let ring = vec![
            [1823.7, -988.],
            [1840.7, -971.],
            [1823.6, -954.2],
            [1806.6, -971.2],
        ];
        let b = eo_data::Building {
            id: format!("sf-building-{ID}"),
            source: eo_data::BuildingSource::Extract,
            height: 23.,
            closed: false,
            points: ring.iter().flatten().copied().map(f64::from).collect(),
            ring,
            tags: eo_data::BuildingTags {
                building: "commercial".into(),
                amenity: String::new(),
                name: String::new(),
                levels: None,
                height: Some(23.),
                area: Some(577.),
                trade_source: None,
                addr: String::new(),
            },
        };
        let host = Supermarket::load(&b, &|_, _| 2., &root, &kit, &mut table)?;
        let mut scene = Scene {
            vertices: Vec::new(),
            indices: Vec::new(),
            objects: Vec::new(),
            stats: Default::default(),
            world_min: [0.; 3],
            world_max: [0.; 3],
        };
        let h = host.append(&mut scene, &table);
        let before = (
            scene.objects.len(),
            scene.vertices.len(),
            scene.indices.len(),
        );
        let mut panes = market(&host.layout, h, &scene, &table);
        let id = format!("{PREFIX}{ID}/181-158-7");
        assert!(panes.len() >= 2);
        let pane = panes
            .iter()
            .find(|p| p.object == id)
            .expect("measured fixed pane")
            .clone();
        assert!((pane.size[0] - 2.241 * host.layout.across.length() as f32).abs() < 0.002);
        let glass = scene.objects[pane.glass];
        let original = table.gpu[glass.material as usize];
        assert!(original.is_blend());
        assert!(!camera_cutout(&glass, &table.gpu));
        // No selected opening or no supported maps must leave the original draw intact.
        install(&mut scene, &table, &mut panes, selected(None), None, true);
        let selected = BTreeSet::from([id.clone()]);
        let mut unsupported = panes.clone();
        install(
            &mut scene,
            &table,
            &mut unsupported,
            selected.clone(),
            None,
            false,
        );
        assert!(
            unsupported
                .iter()
                .all(|p| p.unavailable.is_some() && p.row.is_none())
        );
        assert_eq!(
            (
                scene.objects.len(),
                scene.vertices.len(),
                scene.indices.len()
            ),
            before
        );
        let (mut mesh, tile) = cook(&kit, &mut table)?;
        assert_eq!(mesh.texture_layer_count(), 1);
        // The shared array takes ownership before the installer sees the pane.
        assert_eq!(mesh.take_texture_maps().len(), 1);
        mesh.bind_texture_layers(&mut table, 17);
        install(
            &mut scene,
            &table,
            &mut panes,
            selected,
            Some((&mesh, tile)),
            true,
        );
        assert_eq!(panes.iter().filter(|p| p.row.is_some()).count(), 1);
        let installed = receipt(
            panes.iter().find(|p| p.object == id).unwrap(),
            true,
            &scene,
            &table,
            Some(&mesh),
        );
        let failed = receipt(
            unsupported.iter().find(|p| p.object == id).unwrap(),
            true,
            &scene,
            &table,
            None,
        );
        assert_eq!(installed["screen_source"]["layer"], 17);
        assert!(failed["screen_source"].is_null());
        assert_eq!(installed["glass"], failed["glass"]);
        assert_eq!(installed["row"], before.0);
        assert!(installed["unavailable"].is_null());
        assert!(failed["row"].is_null() && failed["unavailable"].is_string());
        assert_eq!(
            installed["normal"],
            serde_json::json!(pane.normal.to_array())
        );
        assert_eq!(
            panes.iter().find(|p| p.object == id).unwrap().row,
            Some(before.0)
        );
        assert_eq!(scene.objects.len(), before.0 + 1);
        let screen = &scene.objects[before.0];
        assert!(camera_cutout(screen, &table.gpu));
        assert!(exact_cutout_source(screen, &scene.vertices, &scene.indices));
        assert!(eo_render::cluster_geometry::rigid_source_supported(
            &scene.vertices,
            &scene.indices,
            screen
        ));
        assert_eq!(screen.index_count, 12);
        assert_eq!(table.gpu[screen.material as usize].layer, 17);
        let v = &scene.vertices[before.1..];
        assert_eq!(v[2].color, pack_uv0_f16([pane.size[0] / tile, 0.]));
        assert_eq!(v[2].color, v[6].color);
        let surface = host.layout.local_to_world(1.8125, 1.585, 0.072);
        for v in v {
            let gap = (Vec3::from(v.pos).as_dvec3() - surface).dot(pane.normal.as_dvec3());
            assert!((gap - GAP).abs() < EPS);
        }
        assert_eq!(scene.objects[pane.glass], glass);
        assert_eq!(table.gpu[glass.material as usize], original);

        // The two sides share one source identity. A change to the back
        // face, its UVs, or the rebased material must change that identity.
        let source = |scene: &Scene, table: &MaterialTable| {
            screen_source(before.0, scene, table, &mesh).unwrap()["sha256"].clone()
        };
        let digest = installed["screen_source"]["sha256"].clone();
        assert_eq!(digest.as_str().unwrap().len(), 64);
        let mat = screen.material as usize;
        scene.vertices[before.1 + 6].color ^= 1;
        assert_ne!(source(&scene, &table), digest);
        scene.vertices[before.1 + 6].color ^= 1;
        scene.indices.swap(before.2, before.2 + 1);
        assert_ne!(source(&scene, &table), digest);
        scene.indices.swap(before.2, before.2 + 1);
        let sheet = table.gpu[mat];
        table.gpu[mat].base[3] = 0.25;
        assert_ne!(source(&scene, &table), digest);
        table.gpu[mat] = sheet;
        mesh.bind_texture_layers(&mut table, 18);
        assert_ne!(source(&scene, &table), digest);
        mesh.bind_texture_layers(&mut table, 17);
        assert_eq!(source(&scene, &table), digest);
        let missing = receipt(
            panes.iter().find(|p| p.object == id).unwrap(),
            true,
            &scene,
            &table,
            None,
        );
        assert!(missing["screen_source"].is_null() && missing["unavailable"].is_string());
        // The same glass must be rejected if it moves or if two otherwise valid
        // objects claim the same location.
        let shell = |rows, moving| Shell {
            id: ID,
            rows,
            base: h.shell_vertex_base,
            perimeter: host
                .layout
                .footprint_xz
                .map(|p| DVec3::new(p[0], host.layout.floor_y, p[1])),
            moving,
        };
        let local = |p| host.layout.world_to_local(p);
        let blocked = shell(pane.glass..pane.glass + 1, vec![0..before.1 as u32]);
        assert!(openings(blocked, &scene, &table, local).is_empty());
        let first = scene.objects.len();
        scene.objects.extend([glass, glass]);
        assert!(openings(shell(first..first + 2, vec![]), &scene, &table, local).is_empty());
        Ok(())
    }
}
