//! Survey-bound sign seats on the context sidewalk outside the walking patch.
//! A missing core hit alone can never promote a post to a context fixture.
use super::{P2, SpatialTriGrid, SurfaceTag, observations::Post, tri_z_at_xy};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
struct Manifest {
    schema_version: u32,
    origin_game_xyz: [f64; 3],
    supports: Vec<Seat>,
}

#[derive(Deserialize)]
pub(super) struct Seat {
    post_id: String,
    plate_ids: Vec<String>,
    point: P2,
    station_xy: P2,
    address_id: String,
    triangle: [[f64; 3]; 3],
}

pub(super) fn load(
    observations: Option<&Path>,
    posts: &[Post],
    inventory: &[serde_json::Value],
    origin: [f64; 3],
) -> Result<HashMap<String, Seat>> {
    let mut supported = HashMap::new();
    let Some(path) = observations.map(|p| p.with_extension("halo_supports.json")) else {
        return Ok(supported);
    };
    if !path.try_exists()? {
        return Ok(supported);
    }
    let manifest: Manifest = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(
        manifest.schema_version == 1 && manifest.origin_game_xyz == origin,
        "halo support belongs to another street frame"
    );
    for seat in manifest.supports {
        let post = posts
            .iter()
            .find(|p| p.id == seat.post_id)
            .with_context(|| format!("unknown halo support {}", seat.post_id))?;
        ensure!(
            post.point == seat.point
                && !post.plates.is_empty()
                && post.plates.len() == seat.plate_ids.len()
                && !seat.address_id.is_empty(),
            "stale halo seat {}",
            seat.post_id
        );
        for (plate, id) in post.plates.iter().zip(&seat.plate_ids) {
            let item = inventory
                .iter()
                .find(|row| row["asset_id"] == id.as_str())
                .with_context(|| format!("missing halo inventory {id}"))?;
            ensure!(
                plate["id"] == id.as_str()
                    && plate["record"] == "SFMTA"
                    && item["status_code"] == "IS"
                    && item["point"] == plate["point"]
                    && item["sign_support"] == plate["support"]
                    && item["sign_code"] == plate["code"]
                    && item["corner_side_facing"] == plate["corner"]
                    && item["loc_spec"].is_string()
                    && plate["support"] != "OVERHEAD MAST ARM",
                "unverified context post {id}"
            );
        }
        ensure!(
            supported.insert(seat.post_id.clone(), seat).is_none(),
            "duplicate halo seat"
        );
    }
    Ok(supported)
}

pub(super) fn grounded(
    seat: &Seat,
    xy: P2,
    inner: &SpatialTriGrid,
    context: &SpatialTriGrid,
    core_radius: f64,
    context_radius: f64,
) -> Result<(f64, SurfaceTag)> {
    let [x, y] = xy;
    ensure!(
        x.hypot(y) > core_radius
            && x.hypot(y) + 0.53 < context_radius
            && (x - seat.station_xy[0]).hypot(y - seat.station_xy[1]) < 18.,
        "context station outside its supported block"
    );
    checked_footprint(
        &seat.triangle,
        xy,
        inner,
        context,
        core_radius,
        context_radius,
    )
}

/// All outer supports require the same observed triangle and entire ring.
/// Authorization for an address or a crossing is checked by the caller.
pub(super) fn checked_footprint(
    triangle: &[[f64; 3]; 3],
    [x, y]: P2,
    inner: &SpatialTriGrid,
    context: &SpatialTriGrid,
    core_radius: f64,
    context_radius: f64,
) -> Result<(f64, SurfaceTag)> {
    ensure!(
        x.hypot(y) > core_radius && x.hypot(y) + 0.53 < context_radius,
        "exterior support out of range"
    );
    witness(triangle, [x, y], context, Some(inner))
}

/// A surveyed crossing head in the playable mesh needs the same precise
/// contact and full support as an exterior one. It must also pass the usual
/// clearance checks for street furniture before it can be exported.
pub(super) fn checked_core(
    triangle: &[[f64; 3]; 3],
    [x, y]: P2,
    inner: &SpatialTriGrid,
    radius: f64,
) -> Result<(f64, SurfaceTag)> {
    ensure!(x.hypot(y) <= radius, "core support out of range");
    witness(triangle, [x, y], inner, None)
}

fn witness(
    triangle: &[[f64; 3]; 3],
    [x, y]: P2,
    mesh: &SpatialTriGrid,
    excluded: Option<&SpatialTriGrid>,
) -> Result<(f64, SurfaceTag)> {
    let clear = |u, v| excluded.is_none_or(|other| other.raycast_down(u, v, 80.).is_none());
    let (z, tag) = mesh
        .raycast_down(x, y, 80.)
        .context("missing sidewalk support")?;
    ensure!(
        tag == SurfaceTag::Sidewalk && clear(x, y),
        "post must bear on its own sidewalk"
    );
    let expected = tri_z_at_xy(triangle, x, y).context("seat outside recorded triangle")?;
    ensure!(
        (z - expected).abs() < 0.0001
            && mesh.tris.iter().any(|t| t.tag == SurfaceTag::Sidewalk
                && t.v
                    .iter()
                    .zip(*triangle)
                    .all(|(a, b)| a.iter().zip(b).all(|(&u, v)| (u - v).abs() < 0.00001))),
        "ground triangle does not match the registered seat"
    );
    for i in 0..8 {
        let a = i as f64 * std::f64::consts::FRAC_PI_4;
        let [u, v] = [x + 0.53 * a.cos(), y + 0.53 * a.sin()];
        ensure!(
            clear(u, v)
                && matches!(
                    mesh.raycast_down(u, v, 80.),
                    Some((_, SurfaceTag::Sidewalk))
                ),
            "sign perimeter leaves its sidewalk"
        );
    }
    Ok((z, tag))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WalkTri;
    fn ground(tag: SurfaceTag) -> SpatialTriGrid {
        SpatialTriGrid::build(
            vec![WalkTri {
                v: [[9., -2., 1.], [15., -2., 1.], [12., 3., 1.]],
                tag,
                min_xy: [9., -2.],
                max_xy: [15., 3.],
            }],
            2.,
        )
    }
    #[test]
    fn core_mount_only_accepts_a_matching_sidewalk_and_perimeter() {
        let mesh = ground(SurfaceTag::Sidewalk);
        let mut v = mesh.tris[0].v;
        assert!(checked_core(&v, [12., 0.], &mesh, 20.).is_ok());
        assert!(checked_core(&v, [12., 0.], &mesh, 11.).is_err());
        assert!(checked_core(&v, [12., 2.8], &mesh, 20.).is_err());
        assert!(checked_core(&v, [12., 0.], &ground(SurfaceTag::Asphalt), 20.).is_err());
        v[1][1] += 0.001;
        assert!(checked_core(&v, [12., 0.], &mesh, 20.).is_err());
    }
    #[test]
    fn context_support_requires_the_exact_exterior_sidewalk_triangle() {
        let empty = SpatialTriGrid::build(Vec::new(), 2.);
        let exterior = ground(SurfaceTag::Sidewalk);
        let mut seat = Seat {
            post_id: "fixture".to_owned(),
            plate_ids: vec!["test".to_owned()],
            point: [12., 0.],
            station_xy: [12., 0.],
            address_id: "test".to_owned(),
            triangle: exterior.tris[0].v,
        };
        let valid = |seat: &Seat, inner: &SpatialTriGrid, outer: &SpatialTriGrid, xy: P2| {
            grounded(seat, xy, inner, outer, 10., 20.).is_ok()
        };
        assert!(valid(&seat, &empty, &exterior, [12., 0.]));
        assert!(!valid(
            &seat,
            &empty,
            &ground(SurfaceTag::Asphalt),
            [12., 0.]
        ));
        assert!(!valid(&seat, &exterior, &exterior, [12., 0.]));
        assert!(!valid(&seat, &empty, &exterior, [12., 2.8]));
        assert!(!valid(&seat, &empty, &exterior, [25., 0.]));
        seat.triangle[0][2] += 0.1;
        assert!(!valid(&seat, &empty, &exterior, [12., 0.]));
    }
}
