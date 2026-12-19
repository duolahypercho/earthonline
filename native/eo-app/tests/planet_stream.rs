//! The normal city ground, camera and snapshot contracts consuming the same
//! streamed point. No rendering device, window, server or simulation loop.
use eo_data::{DataPaths, ElevationGrid, Frame, SEA_LEVEL_Y, geo::GeoFrame, planet::*};
use eo_net::snapshot::{self, QState};
use eo_player::{
    world::{BuildingSet, CollisionWorld, ElevationGround, GroundProvider, layer},
    world_ground::{PlanetDem, RegionalDem, WorldGround},
};
use eo_render::camera::Camera;
use glam::{DVec3, Vec3};
use std::sync::Arc;

#[test]
fn planet_stream_city_collision_camera_and_snapshot_share_a_point() {
    let paths = DataPaths::discover().unwrap();
    let city = GeoFrame::new(Frame::sf(), 1., 1.);
    let grid = Arc::new(
        ElevationGrid::decode(&eo_data::read_maybe_gzip(&paths.sf("sf-elevation.bin.gz")).unwrap())
            .unwrap(),
    );
    // A sample on the player's collision lattice beyond the real survey
    // edge, inside the band that hands off to the regional DEM.
    let x = 4.;
    let z = grid.max_z() + 28.;
    let (lat, lon) = city.lat_lon(x, z);
    let p = GeoPos::new(lat, lon, 0.).unwrap();
    let owner = CellId::at(p, DETAIL_LEVEL).unwrap();
    // Deliberately nonzero test separation exercises both vertical conversions.
    let separation = -25.;
    let mut terrain = Terrain::new(Relief::load(&paths).unwrap(), separation).unwrap();
    terrain
        .mount(SfSurvey::load(&paths, eo_farshore::EDGE_BLEND_M).unwrap())
        .unwrap();
    let mut stream = Stream::new(TileStore::new(terrain, None), 640).unwrap();
    assert!(stream.pump(p, owner, 640).unwrap().settled);
    let point = stream.detail_surface(p).unwrap();
    let location = point.geodetic().unwrap();
    let dem = Arc::new(PlanetDem::new(stream.near_surface(), city, None));
    let height = dem.sample_game(x, z).unwrap();
    assert!((height - (location.height() - separation + SEA_LEVEL_Y)).abs() < 1e-7);
    let city_ground = Arc::new(ElevationGround(grid.clone()));
    let composite = Arc::new(WorldGround::new(
        city_ground.clone(),
        grid.clone(),
        Some(dem.clone()),
    ));
    assert_eq!(composite.ground_y(x, z), height);
    assert_eq!(composite.ground_y(0., 0.), city_ground.ground_y(0., 0.));
    let mut world = CollisionWorld::new(composite, Arc::new(BuildingSet::empty()), 1);
    let origin = DVec3::new(x, height + 2., z);
    world.load_blocking(origin, 1.);
    let hit = world
        .raycast(origin, -DVec3::Y, 4., layer::WORLD, None)
        .expect("streamed ground collider");
    assert!(
        (hit.point.y - height).abs() < 0.001,
        "ray {:?}, surface {height}",
        hit.point
    );

    // A network zone uses the cell anchor. The zone is external to QState.
    // Preserve existing positions, IDs and bit units across a camera cut.
    let anchor = owner.frame();
    let [xq, yq, zq] = anchor.local(point).map(snapshot::q_pos);
    let state = QState {
        x: xq,
        y: yq,
        z: zq,
        ..QState::default()
    };
    let shown = snapshot::show(17, &state);
    assert_eq!(shown.id, 17);
    let received = anchor.world(shown.pos);
    assert!(received.distance(point) <= 3f64.sqrt() * snapshot::POS_UNIT / 2.);

    // Render and interest origins need not coincide. Rebase 2 km from
    // the original eye, then project the same point with the real relative
    // camera matrix. Its projected centre must agree to a subpixel.
    let far = anchor.world([2000., 0., 0.]).geodetic().unwrap();
    stream.pump(far, owner, 0).unwrap();
    let eye = anchor.world([0., 2., 10.]).geodetic().unwrap();
    let delta = stream.pump(eye, owner, 0).unwrap();
    assert!(delta.rebased);
    for frame in [delta.previous.unwrap(), delta.current] {
        let eye_m = DVec3::from_array(frame.local(eye.ecef()));
        let target_m = DVec3::from_array(frame.local(received));
        let d = (target_m - eye_m).normalize();
        let camera = Camera::new(
            eye_m.as_vec3(),
            d.x.atan2(-d.z) as f32,
            d.y.asin() as f32,
            16. / 9.,
        );
        let relative = (target_m - eye_m).as_vec3();
        let ndc = camera.view_proj_rel().project_point3(relative);
        assert!(
            ndc.is_finite() && ndc.truncate().length() * 960. < 0.01,
            "{ndc:?}"
        );
        assert!((0.0..=1.).contains(&ndc.z));
        let patch = &stream.patches()[&owner];
        let v = Vec3::from_array(patch.local_vertex(8, 8, frame));
        assert!(
            frame
                .world(v.as_dvec3().to_array())
                .distance(patch.point(8, 8))
                < 0.001
        );
    }
    // An old immutable collision job can finish after eviction. A new
    // generation may only report surfaces it actually has.
    let remote = GeoPos::new(-45., 170., 400000.).unwrap();
    stream
        .pump(remote, CellId::at(remote, 5).unwrap(), 640)
        .unwrap();
    assert_eq!(dem.sample_game(x, z), Some(height));
    assert_eq!(
        PlanetDem::new(stream.near_surface(), city, None).sample_game(x, z),
        None
    );
}
