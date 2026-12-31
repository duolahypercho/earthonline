//! Place furniture in physical metres while the enclosing walls follow the surveyed lot.
use super::{Point, ProbeVolume, corners};
use anyhow::{Result, ensure};
use glam::{DMat3, DMat4, DVec2, DVec3, Mat4};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
pub(super) struct MetricAssembly {
    anchor: Point,
    pub(super) components: Vec<String>,
    pub(super) boxes: Vec<usize>,
    /// Fitted exports already contain the source lot's inverse scale and skew.
    /// Each column spans one physical metre in that assembly's parcel frame.
    parcel_axes: Option<[Point; 3]>,
}

pub(super) struct Layout {
    pub nodes: HashMap<String, Mat4>,
    pub boxes: Vec<Option<DMat4>>,
}

/// Two authored arrangements of the same furniture. Slide the pieces as the
/// floor narrows, keeping their dimensions and the floor plan independent.
#[derive(Deserialize)]
pub(super) struct Clearance {
    across_range: [f64; 2],
    placements: Vec<Slide>,
}

#[derive(Deserialize)]
struct Slide {
    components: Vec<String>,
    boxes: Vec<usize>,
    offset_m: [f64; 2],
    align_to_back_at: Option<Point>,
}

impl Layout {
    pub fn new(
        groups: &[MetricAssembly],
        count: usize,
        across: DVec2,
        back: DVec2,
        height: f64,
    ) -> Result<Self> {
        let mut nodes = HashMap::new();
        let mut boxes = vec![None; count];
        let horizontal = |v: DVec2| DVec3::new(v.x, 0., v.y);
        let site = DMat3::from_cols(horizontal(across), DVec3::Y * height, horizontal(back));
        ensure!(
            site.determinant().abs() > 1e-6,
            "degenerate furnished house footprint"
        );
        let x = across.normalize();
        let z = x.perp() * x.perp_dot(back).signum();
        let metres = DMat3::from_cols(horizontal(x), DVec3::Y, horizontal(z));
        let correction = DMat4::from_mat3(site.inverse() * metres);
        for group in groups {
            let a = DVec3::from(group.anchor);
            let placement = if let Some(columns) = group.parcel_axes {
                let axes = DMat3::from_cols_array_2d(&columns);
                ensure!(axes.determinant().abs() > 1e-6 && axes.is_finite(),
                        "degenerate fitted furniture frame");
                // Keep the long axis on its installed bearing. Remove the lot's
                // scale and shear from both the assembly and its collision.
                let x = (site * axes.x_axis).with_y(0.).try_normalize()
                    .ok_or_else(|| anyhow::anyhow!("vertical fitted furniture axis"))?;
                let z = x.cross(DVec3::Y) * (site.determinant() * axes.determinant()).signum();
                let aligned = DMat3::from_cols(x, DVec3::Y, z);
                DMat4::from_mat3(site.inverse() * aligned * axes.inverse())
            } else {
                correction
            };
            let matrix = DMat4::from_translation(a) * placement * DMat4::from_translation(-a);
            for name in &group.components {
                ensure!(
                    nodes.insert(name.clone(), matrix.as_mat4()).is_none(),
                    "duplicate furniture component {name}"
                );
            }
            for &i in &group.boxes {
                ensure!(
                    i < count && boxes[i].is_none(),
                    "invalid furniture collision box {i}"
                );
                boxes[i] = Some(matrix);
            }
        }
        Ok(Self { nodes, boxes })
    }

    pub fn arrange(&mut self, plan: &Clearance, across: DVec2, back: DVec2) -> Result<()> {
        let [tight, open] = plan.across_range;
        ensure!(tight.is_finite() && open.is_finite() && open > tight && tight > 0.,
                "invalid furniture width range");
        let amount = ((open - across.length()) / (open - tight)).clamp(0., 1.);
        let x = across.normalize();
        let z = x.perp() * x.perp_dot(back).signum();
        let det = across.perp_dot(back);
        let mut moved = std::collections::HashSet::new();
        let mut solids = std::collections::HashSet::new();
        for part in &plan.placements {
            let [dx, dz] = part.offset_m;
            let shift = (x * dx + z * dz) * amount;
            ensure!(shift.is_finite(), "invalid furniture clearance");
            let mut by = DMat4::from_translation(DVec3::new(
                shift.perp_dot(back) / det, 0., across.perp_dot(shift) / det,
            ));
            if let Some(anchor) = part.align_to_back_at {
                // A built-in run follows the wall. Rotate in metres around
                // the back corner, before returning to parcel coordinates.
                let at = DVec3::from(anchor);
                let axes = |u: DVec2, v: DVec2| DMat3::from_cols(
                    DVec3::new(u.x, 0., u.y), DVec3::Y, DVec3::new(v.x, 0., v.y),
                );
                let into = DMat4::from_mat3(axes(across, back).inverse() * axes(x, z));
                let angle = back.dot(x).atan2(back.dot(z)) * amount;
                by = by * DMat4::from_translation(at) * into * DMat4::from_rotation_y(angle)
                    * into.inverse() * DMat4::from_translation(-at);
            }
            for name in &part.components {
                ensure!(moved.insert(name), "duplicate furniture slide {name}");
                let m = self.nodes.get_mut(name)
                    .ok_or_else(|| anyhow::anyhow!("missing movable furniture {name}"))?;
                *m = by.as_mat4() * *m;
            }
            for &i in &part.boxes {
                ensure!(solids.insert(i), "duplicate furniture slide box {i}");
                let m = self.boxes.get_mut(i).and_then(Option::as_mut)
                    .ok_or_else(|| anyhow::anyhow!("missing movable furniture box {i}"))?;
                *m = by * *m;
            }
        }
        Ok(())
    }

    pub fn probe(&self, name: &str, volume: &ProbeVolume) -> ProbeVolume {
        let Some(m) = self.nodes.get(name) else {
            return volume.clone();
        };
        let points = corners(volume.min.map(f64::from), volume.max.map(f64::from))
            .map(|p| m.transform_point3(DVec3::from(p).as_vec3()));
        let min = points.into_iter().reduce(|a, b| a.min(b)).unwrap();
        let max = points.into_iter().reduce(|a, b| a.max(b)).unwrap();
        ProbeVolume {
            min: min.to_array(),
            max: max.to_array(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_casework_and_seat_collision_stay_inside_the_shell() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join(super::super::FINISH_DIR).join("patina/furniture");
        for folder in [dir.clone(), dir.join("photo")] {
            let manifest: super::super::Manifest =
                serde_json::from_slice(&std::fs::read(folder.join("terrace.provenance.json")).unwrap()).unwrap();
            let data = eo_assets::glb::read_verified(&manifest.asset.path(&root), &manifest.asset).unwrap();
            let groups = &manifest.metric_assemblies;
            let plan = manifest.clearance.as_ref().unwrap();
            let selected = |name: &str| !matches!(name.split(" - ").next().unwrap(),
                "base-cabinets" | "oven-range" | "brass-faucet" | "sink-basin" | "oak-sideboard"
                | "range-hood" | "kitchen-tiles" | "enamel-stockpot" | "enamel-refrigerator");
            // The survey is slightly skewed. Cover both authored poses and
            // an intermediate footprint with interpolated offsets.
            for t in [0., 0.5, 1.] {
                let [small, large] = plan.across_range;
                let w = small + t * (large - small);
                let across = DVec2::X * w;
                let back = DVec2::new(0.022, 0.990) * w;
                let mut layout = Layout::new(groups, manifest.boxes.len(), across, back, 1.).unwrap();
                layout.arrange(plan, across, back).unwrap();
                let inside = |p: DVec3| p.x > 0. && p.x < 7. && p.z > 0. && p.z < 13.;
                let (model, _, _, _) =
                    eo_assets::glb::cook_furnished_glb_filtered(&data, &layout.nodes, false, Some(&selected)).unwrap();
                assert!(!model.positions.is_empty());
                for p in model.positions {
                    assert!(inside(glam::Vec3::from(p).as_dvec3()), "casework through the shell at {p:?}");
                }
                for slide in &plan.placements {
                    for &i in &slide.boxes {
                        let [a, b] = manifest.boxes[i];
                        let m = layout.boxes[i].unwrap();
                        for p in corners(a, b) {
                            assert!(inside(m.transform_point3(DVec3::from(p))), "casework box {i} at {p:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fitted_mesh_and_contact_share_one_metre_frame_on_a_new_lot() {
        let axes = DMat3::from_cols(
            DVec3::new(0.16, 0., -0.78), DVec3::Y, DVec3::new(0.72, 0., 0.11),
        );
        let pivot = DVec3::new(2.1, 0., 6.7);
        let group = MetricAssembly {
            anchor: pivot.to_array(),
            components: vec!["seat".into()],
            boxes: vec![0],
            parcel_axes: Some(axes.to_cols_array_2d()),
        };
        let across = DVec2::new(-0.4, 0.93);
        let back = DVec2::new(1.14, 0.34);
        let layout = Layout::new(&[group], 1, across, back, 1.2).unwrap();
        let site = DMat3::from_cols(
            DVec3::new(across.x, 0., across.y), DVec3::Y * 1.2, DVec3::new(back.x, 0., back.y),
        );
        let mesh = layout.nodes["seat"].as_dmat4();
        let contact = layout.boxes[0].unwrap();
        let at = |v| site * (contact.transform_point3(pivot + axes * v) - pivot);
        assert!(at(DVec3::ZERO).length() < 1e-10);
        assert!(at(DVec3::Y * 0.45).distance(DVec3::Y * 0.45) < 1e-10);
        let (x, z) = (at(DVec3::X), at(DVec3::Z));
        assert!((x.length() - 1.).abs() < 1e-10 && (z.length() - 1.).abs() < 1e-10);
        assert!(x.dot(z).abs() < 1e-10 && x.dot(site * axes.x_axis) > 0. && z.dot(site * axes.z_axis) > 0.);
        let vertex = pivot + axes * DVec3::new(1.12, 0.45, 0.23);
        assert!(mesh.transform_point3(vertex).distance(contact.transform_point3(vertex)) < 1e-6);
    }

    #[test]
    fn furniture_and_collision_keep_their_metres_on_rotated_skewed_and_scaled_lots() {
        let a = [1.3, 10. / 3., 7.2];
        for (across, back, h) in [
            (DVec2::new(1.3, -0.11), DVec2::new(0.13, 1.29), 1.0),
            (DVec2::new(0., 0.84), DVec2::new(1.67, 0.2), 1.23),
        ] {
            let group = MetricAssembly {
                anchor: a,
                components: vec!["chair".into()],
                boxes: vec![1],
                parcel_axes: None,
            };
            let layout = Layout::new(&[group], 2, across, back, h).unwrap();
            let world = |p: DVec3| {
                DVec3::new(
                    across.x * p.x + back.x * p.z,
                    h * p.y,
                    across.y * p.x + back.y * p.z,
                )
            };
            let m = layout.nodes["chair"].as_dmat4();
            let origin = DVec3::from(a);
            let p = |v| world(m.transform_point3(origin + v));
            assert!(p(DVec3::ZERO).distance(world(origin)) < 1e-5);
            let width = p(DVec3::X * 0.50) - p(DVec3::ZERO);
            let depth = p(DVec3::Z * 0.57) - p(DVec3::ZERO);
            assert!((width.length() - 0.50).abs() < 1e-6 && (depth.length() - 0.57).abs() < 1e-6);
            assert!(width.dot(depth).abs() < 1e-6);
            let seat = origin + DVec3::Y * 0.454;
            assert!(layout.boxes[0].is_none());
            let contact = world(layout.boxes[1].unwrap().transform_point3(seat));
            assert!((contact.y - world(origin).y - 0.454).abs() < 1e-6);
            assert!(contact.distance(world(m.transform_point3(seat))) < 1e-5);
        }
    }
}
