//! Checkout contacts from the same verified mesh and transforms used for drawing.
use super::{CookedModel, ID, PartPlacement, PartTransform, Supermarket, VenueLayout};
use anyhow::{Context, Result, ensure};
use eo_assets::glb::unpack_normal;
use glam::{DVec2, DVec3, Vec3};

#[derive(Debug, Clone, Copy)]
pub(super) struct Surface {
    pub(super) lane: usize,
    pub(super) point: [f64; 3],
    pub(super) normal: [f64; 3],
    pub(super) scanner: [f64; 3],
}

/// Supermarket::load verifies the bytes before cooking. The loader keeps
/// the part name and the original material names, not the manifest digest.
pub(super) fn checkout_surfaces(shop: &Supermarket) -> Result<Vec<Surface>> {
    let site = &shop.layout;
    ensure!(
        site.building_id == ID
            && site.origin == shop.origin
            && site.across == shop.across
            && site.back == shop.back
            && site.floor_y == shop.floor
            && site.ceiling_y == shop.floor + shop.ceiling_h,
        "checkout layout differs from the verified shell"
    );
    let mut parts = shop
        .modular_parts
        .iter()
        .filter(|p| p.name == "checkout-lane");
    let part = parts.next().context("missing checkout-lane part")?;
    ensure!(parts.next().is_none(), "duplicate checkout-lane part");
    surfaces(site, &part.model, &part.placements)
}

fn indices<'a>(model: &'a CookedModel, name: &str) -> Result<&'a [u32]> {
    let mut materials = model
        .materials
        .iter()
        .enumerate()
        .filter(|(_, m)| m.name == name);
    let (id, _) = materials
        .next()
        .with_context(|| format!("missing {name}"))?;
    ensure!(materials.next().is_none(), "duplicate material {name}");
    let mut runs = model.parts.iter().filter(|p| p.material as usize == id);
    let run = runs.next().with_context(|| format!("undrawn {name}"))?;
    ensure!(runs.next().is_none(), "ambiguous mesh for {name}");
    let start = run.first_index as usize;
    let end = start
        .checked_add(run.index_count as usize)
        .context("invalid index range")?;
    let ix = model
        .indices
        .get(start..end)
        .context("checkout index range outside mesh")?;
    ensure!(
        !ix.is_empty()
            && ix.len() % 3 == 0
            && ix.iter().all(|&i| {
                model
                    .positions
                    .get(i as usize)
                    .is_some_and(|p| p.iter().all(|v| v.is_finite()))
                    && (i as usize) < model.normals.len()
            }),
        "invalid {name} triangles"
    );
    Ok(ix)
}

fn vertex(model: &CookedModel, index: u32) -> DVec3 {
    Vec3::from_array(model.positions[index as usize]).as_dvec3()
}

// The exposed face of each authored box is a single rectangle. Use its
// actual triangles, not the center of the material's entire bounding box.
fn face(model: &CookedModel, name: &str, outward: fn(DVec3) -> bool) -> Result<[DVec3; 4]> {
    let mut selected = Vec::new();
    for tri in indices(model, name)?.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| vertex(model, i));
        let n = (b - a)
            .cross(c - a)
            .try_normalize()
            .context("degenerate checkout triangle")?;
        ensure!(
            tri.iter()
                .all(|&i| unpack_normal(model.normals[i as usize]).as_dvec3().dot(n) > 0.99),
            "inconsistent winding or normals on {name}"
        );
        if outward(n) {
            selected.push(tri);
        }
    }
    let [a, b] = selected.as_slice() else {
        anyhow::bail!("missing or ambiguous outward face of {name}");
    };
    let [u, v, w] = [a[0], a[1], a[2]].map(|i| vertex(model, i));
    let shared: Vec<_> = a
        .iter()
        .filter(|i| b.contains(i))
        .map(|&i| vertex(model, i))
        .collect();
    let [p, q] = shared.as_slice() else {
        anyhow::bail!("disconnected or duplicate {name} triangles");
    };
    let r = vertex(
        model,
        *a.iter()
            .find(|i| !b.contains(i))
            .context("missing face corner")?,
    );
    let d = vertex(
        model,
        *b.iter()
            .find(|i| !a.contains(i))
            .context("missing face corner")?,
    );
    // A rectangle's diagonals bisect one another and have the same length.
    ensure!(
        (*p + *q).distance(r + d) < 1e-5 && (p.distance(*q) - r.distance(d)).abs() < 1e-5,
        "nonrectangular {name} face"
    );
    Ok([u, v, w, d])
}

fn center(face: [DVec3; 4]) -> DVec3 {
    (face[0] + face[1] + face[2] + face[3]) * 0.25
}

fn contacts(model: &CookedModel) -> Result<([DVec3; 4], DVec3)> {
    let reader = face(model, "bay-nfc-glow", |n| {
        n.x > 0.8 && n.y > 0.5 && n.z.abs() < 0.01
    })?;
    let glass = face(model, "glass-deli", |n| n.y > 0.99999)?;
    let lo = glass.into_iter().reduce(DVec3::min).unwrap();
    let hi = glass.into_iter().reduce(DVec3::max).unwrap();
    // Distinguish the scanner lid from any other glass on the register.
    for &i in indices(model, "bay-scanner-red")? {
        let p = vertex(model, i);
        ensure!(
            p.x > lo.x
                && p.x < hi.x
                && p.z > lo.z
                && p.z < hi.z
                && p.y <= hi.y
                && hi.y - p.y <= 0.01,
            "scanner aperture is outside its glass"
        );
    }
    ensure!(
        center(reader).x > hi.x && center(reader).y > hi.y,
        "misplaced NFC reader"
    );
    Ok((reader, center(glass)))
}

fn surfaces(
    site: &VenueLayout,
    model: &CookedModel,
    placements: &[PartPlacement],
) -> Result<Vec<Surface>> {
    ensure!(
        site.building_id == ID
            && site.origin.is_finite()
            && site.floor_y.is_finite()
            && (0.95..=1.05).contains(&site.across.length())
            && (0.95..=1.05).contains(&site.back.length())
            && site.across.perp_dot(site.back) > 0.90
            && placements.len() == 3
            && site.checkout_lanes.len() == placements.len(),
        "invalid Bay Market checkout frame or lane count"
    );
    let (reader, scanner) = contacts(model)?;
    let mut result = Vec::with_capacity(placements.len());
    for (index, (lane, placement)) in site.checkout_lanes.iter().zip(placements).enumerate() {
        ensure!(
            lane.lane == index
                && placement.scale == [1.; 3]
                && placement.yaw_deg.is_finite()
                && placement.pos.iter().all(|v| v.is_finite())
                && placement.pos[1] == 0.,
            "invalid checkout placement for lane {index}"
        );
        let transform = PartTransform::from_placement(placement);
        let world = |p: DVec3| {
            let q = transform.local_point(p.as_vec3().to_array());
            site.local_to_world(q.x, q.y, q.z)
        };
        let [a, b, c, d] = reader.map(world);
        let point = center([a, b, c, d]);
        let scanner = world(scanner);
        // Transform the actual face edges. Their cross product gives the
        // inverse-transpose normal even on a skewed footprint.
        let normal = (b - a)
            .cross(c - a)
            .try_normalize()
            .context("collapsed NFC face")?;
        let toward = |mark: DVec3, facing: DVec2, target: DVec3| {
            let delta = DVec2::new(target.x - mark.x, target.z - mark.z);
            (mark.y - site.floor_y).abs() < 1e-4
                && (facing.length() - 1.).abs() < 1e-4
                && (0.3..=1.1).contains(&delta.dot(facing))
                && delta.perp_dot(facing).abs() < 0.2
        };
        ensure!(
            toward(lane.shopper, lane.shopper_facing, point)
                && toward(lane.cashier, lane.cashier_facing, scanner)
                && lane.shopper_facing.dot(lane.cashier_facing) < -0.99
                && DVec2::new(normal.x, normal.z).dot(lane.shopper_facing) < -0.75
                && normal.y > 0.45
                && scanner.y > site.floor_y
                && point.y < site.ceiling_y,
            "misaligned checkout surfaces for lane {index}"
        );
        ensure!(
            result
                .iter()
                .all(|s: &Surface| DVec3::from_array(s.point).distance(point) > 1.),
            "duplicate checkout surface"
        );
        result.push(Surface {
            lane: index,
            point: point.to_array(),
            normal: normal.to_array(),
            scanner: scanner.to_array(),
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::super::{CheckoutLaneLayout, Manifest, PROVENANCE_FILE, SUPERMARKET_DIR};
    use super::*;
    use std::path::Path;

    // Load just the verified checkout GLB, without a city, scene or renderer.
    fn fixture() -> Result<(VenueLayout, CookedModel, Vec<PartPlacement>)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let bytes = std::fs::read(root.join(SUPERMARKET_DIR).join(PROVENANCE_FILE))?;
        let manifest: Manifest = serde_json::from_slice(&bytes)?;
        let part = manifest
            .parts
            .iter()
            .find(|p| p.name == "checkout-lane")
            .context("missing lane")?;
        let raw = eo_assets::glb::read_verified(&part.asset.path(&root), &part.asset)?;
        let (model, _) = eo_assets::glb::cook_glb_with_uv0(&raw)?;
        let origin = DVec2::new(1200., -850.);
        let across = DVec2::new(-0.7125, 0.7);
        let back = DVec2::new(-0.708333, -0.708333);
        let floor_y = 17.25;
        let world = |[x, y, z]: [f64; 3]| {
            let p = origin + across * x + back * z;
            DVec3::new(p.x, floor_y + y, p.y)
        };
        let lanes = manifest
            .smart_objects
            .checkout_lanes
            .iter()
            .map(|lane| CheckoutLaneLayout {
                lane: lane.lane,
                cashier: world(lane.cashier_local),
                cashier_facing: across.normalize(),
                shopper: world(lane.shopper_local),
                shopper_facing: -across.normalize(),
                queue: lane.queue_locals.iter().copied().map(world).collect(),
            })
            .collect();
        let site = VenueLayout {
            building_id: manifest.building_id,
            name: manifest.name,
            footprint_xz: [
                origin + 24. * back,
                origin,
                origin + 24. * across,
                origin + 24. * (across + back),
            ]
            .map(|p| p.to_array()),
            floor_y,
            ceiling_y: floor_y + manifest.ceiling_height_m,
            entrance: DVec3::ZERO,
            entrance_normal: -back.normalize(),
            approach_outside: DVec3::ZERO,
            vestibule_inside: DVec3::ZERO,
            opening_width_m: 0.,
            door_trigger_radius_m: 0.,
            cart_dispensers: Vec::new(),
            shelf_slots: Vec::new(),
            checkout_lanes: lanes,
            local_obstacles: manifest.boxes,
            origin,
            across,
            back,
        };
        Ok((site, model, part.placements.clone()))
    }

    #[test]
    fn verified_checkout_face_centers_and_normals_follow_the_skewed_floor() -> Result<()> {
        let (site, model, placements) = fixture()?;
        let result = surfaces(&site, &model, &placements)?;
        assert_eq!(result.len(), 3);
        for (lane, surface) in result.iter().enumerate() {
            assert_eq!(surface.lane, lane);
            let reader = site.world_to_local(DVec3::from_array(surface.point));
            let glass = site.world_to_local(DVec3::from_array(surface.scanner));
            let base = DVec3::from_array(placements[lane].pos);
            assert!(reader.distance(base + DVec3::new(0.277554, 1.140865, -0.26)) < 1e-5);
            assert!(glass.distance(base + DVec3::new(-0.10, 0.952, -0.26)) < 1e-5);
            let n = DVec3::from_array(surface.normal);
            let tangent = DVec3::new(
                -0.529919 * site.across.x,
                0.848048,
                -0.529919 * site.across.y,
            );
            assert!((n.length() - 1.).abs() < 1e-7);
            assert!(n.dot(tangent).abs() < 1e-5);
            assert!((n.x * site.back.x + n.z * site.back.y).abs() < 1e-7);
            // The shopper mark locates the feet. The tilted reader plane
            // passes above that mark. Check the same right shoulder used by
            // MarketFloor::fits_registers, with the lane facing in world XZ.
            let mark = &site.checkout_lanes[lane];
            let facing = mark.shopper_facing;
            let feet = mark.shopper - DVec3::from_array(surface.point);
            let shoulder = feet + DVec3::new(-0.18 * facing.y, 1.37, 0.18 * facing.x);
            assert!(n.y > 0.5);
            assert!((n.dot(feet) + 0.017324).abs() < 1e-5);
            assert!(
                (n.dot(shoulder) - 0.709384).abs() < 1e-5 && shoulder.length() <= 0.83,
                "lane {lane} shoulder signed distance {} and reach {}",
                n.dot(shoulder),
                shoulder.length()
            );
        }
        Ok(())
    }

    #[test]
    fn checkout_rejects_mirrored_or_mismatched_lanes() -> Result<()> {
        let (mut site, model, mut placements) = fixture()?;
        placements.swap(0, 1);
        assert!(surfaces(&site, &model, &placements).is_err());
        placements.swap(0, 1);
        placements[0].scale[0] = -1.;
        assert!(surfaces(&site, &model, &placements).is_err());
        placements[0].scale[0] = 1.;
        placements[0].yaw_deg = 180.;
        assert!(surfaces(&site, &model, &placements).is_err());
        placements[0].yaw_deg = 0.;
        site.checkout_lanes[0].shopper_facing *= -1.;
        assert!(surfaces(&site, &model, &placements).is_err());
        Ok(())
    }

    #[test]
    fn checkout_rejects_ambiguous_faces_bad_winding_and_missing_aperture() -> Result<()> {
        let (_, model, _) = fixture()?;
        let mut duplicate = model.clone();
        let material = model
            .materials
            .iter()
            .find(|m| m.name == "bay-nfc-glow")
            .unwrap();
        duplicate.materials.push(material.clone());
        assert!(contacts(&duplicate).is_err());
        let mut reversed = model.clone();
        let id = model
            .materials
            .iter()
            .position(|m| m.name == "bay-nfc-glow")
            .unwrap();
        let first = model
            .parts
            .iter()
            .find(|p| p.material as usize == id)
            .unwrap()
            .first_index as usize;
        reversed.indices.swap(first, first + 1);
        assert!(contacts(&reversed).is_err());
        reversed.indices[first] = u32::MAX;
        assert!(contacts(&reversed).is_err());
        let mut missing = model;
        missing
            .materials
            .iter_mut()
            .find(|m| m.name == "bay-scanner-red")
            .unwrap()
            .name
            .clear();
        assert!(contacts(&missing).is_err());
        Ok(())
    }
}
