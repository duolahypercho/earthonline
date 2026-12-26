//! A local, content-addressed Blender export. The active receipt is replaced
//! last so starting the game during an export still sees a complete car.
use super::*;
use glam::{Mat4, Vec3};
use serde::Deserialize;

pub const WORKSHOP: Set = Set {
    env: "EO_VEHICLE_WORKSHOP_ROOT",
    dir: "vehicle-workshop",
};

/// Check the indexed geometry after transforms, before any fallback or LOD
/// reduction. A material declared in the file but used by no triangle is absent.
pub(super) fn check_surfaces(body: &mut crate::vehicles::CookedBody) -> Result<()> {
    use std::collections::BTreeSet;
    let mut found = BTreeSet::new();
    let mut errors = BTreeSet::new();
    let half = (body.max[0] - body.min[0]) * 0.5;
    let centre = (body.max[0] + body.min[0]) * 0.5;
    let mut seen = BTreeSet::new();
    for indices in [&body.opaque, &body.glass] {
        for tri in indices.chunks_exact(3) {
            let v = &body.vertices[tri[0] as usize];
            let i = (v.tag & 0xffff) as usize;
            let (role, _) = crate::automotive::blender_slot(&body.material_names[i]);
            if seen.insert(i) {
                if let Some(maps) = body.extension_maps.get(i) {
                    for map in maps {
                        if map.width < 4096 || map.height < 4096 {
                            errors.insert(format!("{role} {:?} is {}x{}, requires 4K", map.kind, map.width, map.height));
                        }
                    }
                }
                if role == "VehicleMirror" {
                    body.materials[i].layer = crate::vehicles::WORKSHOP_MIRROR;
                }
                if matches!(role, "VehicleHeadlampLens" | "VehicleTaillampLens" | "VehicleReverseLens" | "VehicleIndicatorLens") {
                    body.materials[i].layer = super::optics::COVER;
                }
            }
            let x = v.pos[0] - centre;
            let side = if x.abs() < half*0.33 { 0 } else if x > 0. { 1 } else { -1 };
            found.insert((role,side));
        }
    }
    for (role, zones) in [
        ("VehicleMirror", &[-1, 0, 1][..]),
        ("VehicleHeadlampLens", &[-1, 1][..]),
        ("VehicleTaillampLens", &[-1, 1][..]),
        ("VehicleLampReflector", &[-1, 1][..]),
    ] {
        for &zone in zones {
            if !found.contains(&(role,zone)) {
                let where_ = match zone { 1 => "left", -1 => "right", _ => "centre" };
                errors.insert(format!("missing {where_} {role}"));
            }
        }
    }
    for role in ["VehicleWindshield", "VehicleGlass", "VehicleBrakeLamp", "VehicleIndicator", "VehicleReverse"] {
        if !found.iter().any(|(name,_)| *name == role) &&
           !(role == "VehicleGlass" && found.iter().any(|(name,_)| *name == "VehicleGlassTint")) {
            errors.insert(format!("missing {role}"));
        }
    }
    ensure!(errors.is_empty(), "vehicle visual check failed: {}", errors.into_iter().collect::<Vec<_>>().join(" | "));
    Ok(())
}

/// A vehicle appended after cached characters would join their draw range
/// and disable the vehicle-only reflection pipeline. Move only descriptors,
/// preserving model IDs, vertex offsets, rig indices and per-mesh statistics.
pub(super) fn group_vehicle_meshes(lib: &mut Library, old_len: usize) {
    let Some(first) = lib.models.iter()
        .filter(|m| m.class == crate::CLASS_PERSON)
        .flat_map(|m| m.meshes)
        .filter(|&k| (k as usize) < old_len)
        .min() else { return };
    let count = lib.meshes.len() - old_len;
    lib.meshes[first as usize..].rotate_right(count);
    lib.meta.mesh_triangles[first as usize..].rotate_right(count);
    if let Some(d) = &mut lib.dents {
        d.regroup(lib.meshes.len(), first as usize, count);
    }
    for k in lib.models.iter_mut().flat_map(|m| &mut m.meshes) {
        if *k != crate::NO_MESH && *k >= first {
            *k = if (*k as usize) < old_len {
                *k + count as u32
            } else {
                first + (*k - old_len as u32)
            };
        }
    }
}

pub(super) fn pigment(base: [f32; 4]) -> String {
    let [r, g, b, _] = base.map(|v| {
        let c = v.clamp(0., 1.);
        let srgb = if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1. / 2.4) - 0.055
        };
        (srgb * 255.).round() as u8
    });
    format!("#{r:02X}{g:02X}{b:02X}")
}

pub fn available() -> bool {
    WORKSHOP
        .root()
        .is_some_and(|root| root.join("active.json").is_file())
}

/// Use the actual cook without the play fallback or any changes to active.json.
pub fn validate_export(bytes: Vec<u8>, id: &str) -> Result<Vec<&'static str>> {
    let car = LocalCoupe {
        sha256: eo_assets::glb::sha256_hex(&bytes),
        bytes,
        textures: true,
        optics: false,
        workshop: Some(id.to_owned()),
        instruments: true,
    };
    let mut lib = Library::default();
    car.install_checked(&mut lib, CookOptions {
        vehicle_materials: Some(Default::default()),
        car_materials: true,
        car_panels: true,
        gltf_materials: true,
        ..Default::default()
    })?;
    let mut roles = vec!["VehiclePaint"];
    roles.extend(crate::automotive::parts(&lib, "localCoupe").into_iter()
        .map(|i| crate::automotive::SLOTS[i].0));
    Ok(roles)
}

#[derive(Deserialize)]
struct Receipt {
    version: u32,
    id: String,
    sha256: String,
    bytes: u64,
    license: String,
    source: String,
}

pub(super) fn read(root: &Path) -> Result<LocalCoupe> {
    let r: Receipt = serde_json::from_slice(&std::fs::read(root.join("active.json"))?)?;
    ensure!(
        r.version == 1 && !r.source.is_empty() && !r.license.is_empty(),
        "invalid vehicle receipt"
    );
    ensure!(
        (1..=72).contains(&r.id.len())
            && r.id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
        "invalid vehicle ID"
    );
    ensure!(
        r.sha256.len() == 64 && r.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid vehicle digest"
    );
    let path = root.join(format!("{}.glb", r.sha256));
    ensure!(
        path.metadata()?.len() == r.bytes,
        "incomplete vehicle export"
    );
    let bytes = std::fs::read(path)?;
    ensure!(
        eo_assets::glb::sha256_hex(&bytes) == r.sha256,
        "vehicle digest mismatch"
    );
    Ok(LocalCoupe {
        bytes,
        sha256: r.sha256.to_ascii_lowercase(),
        textures: true,
        optics: false,
        workshop: Some(r.id),
        instruments: false,
    })
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Axis {
    Vector([f32; 3]),
    Name(String),
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Hinge {
    hinge_axis: Axis,
    open_sign: f32,
    open_limit_radians: f32,
}

/// A sliding door's way open: node-local points from shut (the origin) to full travel.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Slide {
    slide_path: Vec<[f32; 3]>,
}

impl Slide {
    /// The offset at `t` of the travel (0 to 1) by length along the path.
    fn at(&self, t: f32) -> Vec3 {
        let p = |i: usize| Vec3::from(self.slide_path[i]);
        let legs = 1..self.slide_path.len();
        let mut left = t * legs.clone().map(|i| p(i).distance(p(i - 1))).sum::<f32>();
        for i in legs {
            let leg = p(i).distance(p(i - 1));
            if left <= leg {
                return p(i - 1).lerp(p(i), left / leg.max(1e-6));
            }
            left -= leg;
        }
        p(self.slide_path.len() - 1)
    }
}

/// Fleet hinge extras use the node's local frame. Sample them into the same
/// palette as authored clips. The driver's door already uses its own hinge.
/// A van's second rear door and its sliding door open with the trunk.
pub(super) fn hinges(g: &gltf::Gltf) -> Result<Panels> {
    let scene = g
        .default_scene()
        .or_else(|| g.scenes().next())
        .context("missing vehicle scene")?;
    let mut stack: Vec<_> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    let mut tags = vec![0; g.nodes().len()];
    let mut rows = Vec::new();
    let mut visited = vec![false; tags.len()];
    while let Some((n, parent)) = stack.pop() {
        ensure!(!visited[n.index()], "vehicle nodes must form a hierarchy");
        visited[n.index()] = true;
        let transform = parent * Mat4::from_cols_array_2d(&n.transform().matrix());
        ensure!(
            transform.is_finite() && transform.determinant().abs() > 1e-12,
            "degenerate vehicle transform"
        );
        stack.extend(n.children().map(|child| (child, transform)));
        let slot = match n.name() {
            Some("Hood") => 0,
            Some("Trunk" | "Door_RearL" | "Door_Slide") => 1,
            Some("Door_FR") => 2,
            _ => continue,
        };
        let Some(extra) = n.extras() else { continue };
        let data: serde_json::Value = serde_json::from_str(extra.get())?;
        if data.get("slidePath").is_some() {
            let slide: Slide = serde_json::from_value(data)?;
            ensure!(
                slide.slide_path.len() >= 2
                    && slide.slide_path[0] == [0.; 3]
                    && slide.slide_path.iter().flatten().all(|v| v.is_finite() && v.abs() < 3.),
                "invalid slide"
            );
            let part = 32 + 4 * (rows.len() / (3 * FRAMES)) + slot;
            ensure!(part < 256, "too many vehicle hinges");
            tags[n.index()] = part as u32;
            for frame in 0..FRAMES {
                let off = transform.transform_vector3(slide.at(frame as f32 / (FRAMES - 1) as f32));
                rows.extend_from_slice(&Mat4::from_translation(off).transpose().to_cols_array_2d()[..3]);
            }
            continue;
        }
        if data.get("hingeAxis").is_none() {
            continue;
        }
        let hinge: Hinge = serde_json::from_value(data)?;
        let local = match hinge.hinge_axis {
            Axis::Vector(v) => Vec3::from(v),
            Axis::Name(name) => match name.as_str() {
                "X" => Vec3::X,
                "Y" => Vec3::Y,
                "Z" => Vec3::Z,
                _ => anyhow::bail!("unknown hinge axis"),
            },
        };
        let axis = transform.transform_vector3(local).normalize_or_zero();
        let angle = hinge.open_sign * hinge.open_limit_radians;
        ensure!(
            axis != Vec3::ZERO && angle.is_finite() && angle.abs() <= std::f32::consts::PI,
            "invalid hinge"
        );
        let part = 32 + 4 * (rows.len() / (3 * FRAMES)) + slot;
        ensure!(part < 256, "too many vehicle hinges");
        tags[n.index()] = part as u32;
        let pivot = transform.transform_point3(Vec3::ZERO);
        for frame in 0..FRAMES {
            let t = frame as f32 / (FRAMES - 1) as f32;
            let pose = Mat4::from_translation(pivot)
                * Mat4::from_axis_angle(axis, t * angle)
                * Mat4::from_translation(-pivot);
            rows.extend_from_slice(&pose.transpose().to_cols_array_2d()[..3]);
        }
    }
    Ok(Panels { tags, rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn automotive_blender_pigment_survives_export() {
        let c = crate::hex_linear("#6C3790");
        assert_eq!(pigment([c[0], c[1], c[2], 1.]), "#6C3790");
    }

    #[test]
    fn automotive_van_doors_slide_out_then_back() {
        let slide = Slide { slide_path: vec![[0.; 3], [-0.1, 0., 0.], [-0.1, 0., -1.3]] };
        assert_eq!(slide.at(0.), Vec3::ZERO);
        assert!(slide.at(0.1 / 1.4).distance(Vec3::new(-0.1, 0., 0.)) < 1e-4);
        assert!(slide.at(1.).distance(Vec3::new(-0.1, 0., -1.3)) < 1e-4);
        assert!(slide.at(0.5).distance(Vec3::new(-0.1, 0., -0.6)) < 1e-4);
    }

    #[test]
    fn automotive_workshop_keeps_cars_before_people_and_preserves_lods() {
        use crate::{CLASS_PERSON, CLASS_VEHICLE, GpuMesh, GpuModel, NO_MESH};
        let mut lib = Library::default();
        for (i, class) in [CLASS_VEHICLE, CLASS_PERSON, CLASS_VEHICLE].into_iter().enumerate() {
            let k = i as u32 * 2;
            lib.models.push(GpuModel { class, meshes: [k, k + 1, k + 1, NO_MESH], ..Default::default() });
        }
        for i in 0..6 {
            lib.meshes.push(GpuMesh { first_index: i * 3, index_count: 3, glass_first: 0, glass_count: 0, base_vertex: 0, pad: [0; 3] });
            lib.meta.mesh_triangles.push(i + 10);
        }
        group_vehicle_meshes(&mut lib, 4);
        assert!(lib.models[2].meshes[1] < lib.models[1].meshes[0]);
        for (index, model) in lib.models.iter().enumerate() {
            assert_eq!(model.meshes[3], NO_MESH);
            for (k, level) in model.meshes[..3].iter().zip([0, 1, 1]) {
                let original = 2 * index as u32 + level;
                assert_eq!(lib.meshes[*k as usize].first_index, original * 3);
                assert_eq!(lib.triangles(*k), 10 + original);
            }
        }
    }

    #[test]
    fn automotive_workshop_export() {
        if !WORKSHOP.from_env() {
            eprintln!("No isolated Blender export supplied");
            return;
        }
        let root = WORKSHOP.root().unwrap();
        let car = read(&root).unwrap();
        let g = gltf::Gltf::from_slice(&car.bytes).unwrap();
        let panels = hinges(&g).unwrap();
        assert!(panels.rows.iter().flatten().all(|x| x.is_finite()));
        let mut lib = Library::default();
        car.install(
            &mut lib,
            CookOptions {
                vehicle_materials: Some(Default::default()),
                car_materials: true,
                far_body: true,
                ..Default::default()
            },
        )
        .unwrap();
        let slots = crate::automotive::parts(&lib, "localCoupe");
        assert!(slots.len() > 4);
        assert!(lib.meta.workshop_id.is_some());
        assert!(lib.materials.iter().any(|m| m.flags & crate::M_PAINT != 0));
        assert!(lib.models.last().unwrap().wheel.iter().all(|p| p[1] > 0.));
    }
}
