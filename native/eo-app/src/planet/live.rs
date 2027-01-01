//! State reported alongside the presented camera. A queued jump still
//! shows the previous cut until geometry and collision can change together.
use super::{Flight, FlyMode, GeoPos};
use serde_json::{Value, json};

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum View {
    Flight,
    Streaming,
    Walking,
    // Ground-following camera over water or otherwise unsupported terrain.
    Ground,
    City,
    Player,
}

impl super::Cut {
    // Query the current draw cut only on explicit live requests. Preserve
    // duplicate IDs so a broken publication cannot masquerade as a set.
    fn resident_geometry(&self) -> Vec<(&str, u64, usize)> {
        let mut rows: Vec<(&str, u64, usize)> = self.scene.objects.iter()
            .map(|(p, span)| (p.object.source.as_ref(), p.object.key, span.len() / 3))
            .collect();
        rows.sort_unstable();
        rows
    }

    fn contact_status(&self, walker: &super::Walker) -> Option<Value> {
        use eo_player::world::layer;
        use glam::DVec3;

        let island = self.island.as_ref()?;
        let feet = walker.body.feet();
        let grade = island.ground.support(feet.x, feet.z)?;
        // The collision island stores the terrain in STREET. A WORLD roof
        // can support the walker at the same XZ, well above the terrain.
        let down = |mask, want: &str| island.world.raycast(
            feet + DVec3::Y * 0.25, -DVec3::Y, 0.5, mask, None,
        ).filter(|hit| island.world.collider_kind(hit.collider) == want)
            .map(|hit| json!({"kind": want, "gap_m": feet.y - hit.point.y, "normal_y": hit.normal.y}));

        // MeshSolids batches the exteriors. A WORLD hit here proves elevated
        // solid geometry near a surveyed anchor, without naming its collider
        // after the anchor. Try a bounded set of nearby roofs and courtyards.
        let mut sites = self.scene.objects.iter()
            .filter(|(p, _)| p.object.source.as_ref() == "osm/way")
            .map(|(p, _)| {
                let at = DVec3::from_array(island.ground.frame.local(p.anchor.ecef()));
                ((at.x - feet.x).hypot(at.z - feet.z).to_bits(), p.object.key, at)
            }).collect::<Vec<_>>();
        sites.sort_unstable_by_key(|&(distance, key, _)| (distance, key));
        let solid = sites.iter().take(8).find_map(|&(_, key, at)| {
            [(0., 0.), (6., 0.), (-6., 0.), (0., 6.), (0., -6.)].into_iter()
                .find_map(|(dx, dz)| {
                    let (x, z) = (at.x + dx, at.z + dz);
                    let y = island.ground.support(x, z)?;
                    let hit = island.world.raycast(
                        DVec3::new(x, y + 3000., z), -DVec3::Y, 3010., layer::WORLD, None,
                    )?;
                    let height = hit.point.y - y;
                    let kind = island.world.collider_kind(hit.collider);
                    (kind == "drawn_solid_mesh" && height > 1.).then(|| json!({
                        "kind": kind,
                        "sample_anchor_way": key, "offset_xz_m": [dx, dz],
                        "above_terrain_m": height, "normal_y": hit.normal.y,
                    }))
                })
        });
        Some(json!({
            "cell": format!("{:016x}", island.owner.raw()),
            "grounded": walker.body.grounded, "above_terrain_m": feet.y - grade,
            "terrain": down(layer::STREET, "street"),
            "solid": down(layer::WORLD, "drawn_solid_mesh"),
            "elevated_world_hit": solid,
        }))
    }

    /// Limit the contact query to the nearest surveyed seat, and to an
    /// explicit live status or capture request. Use the attached collision
    /// world so an authored seat alone cannot imply a supporting surface.
    pub(super) fn seat_status(&self, eye: GeoPos) -> Option<Value> {
        use glam::DVec3;
        let scene = &self.scene;
        let camera = DVec3::from_array(scene.frame.local(eye.ecef()));
        let mut seats = scene.objects.iter()
            .filter(|(p, _)| p.resource.family.as_ref() == super::osm::bench::FAMILY)
            .map(|(p, range)| {
                let at = DVec3::from_array(scene.frame.local(p.anchor.ecef()));
                (camera.distance_squared(at), p, range)
            });
        let (mut d2, mut near, mut indices) = seats.next()?;
        let mut nodes = vec![near.object.key];
        for (distance, p, range) in seats {
            nodes.push(p.object.key);
            if distance < d2 {
                (d2, near, indices) = (distance, p, range);
            }
        }
        let pose = near.in_frame(scene.frame);
        let at = DVec3::from_array(pose.translation);
        let front = DVec3::from_array(pose.basis[2]);
        let down = self.island.as_ref().and_then(|island| {
            let origin = at + DVec3::Y * 0.6 + front * 0.03;
            island.world.raycast(origin, -DVec3::Y, 0.25, eo_player::world::layer::WORLD, None)
                .map(|hit| hit.point.y - at.y)
        });
        Some(json!({
            "resident": nodes.len(), "nodes": nodes,
            "nearest": {
                "source": near.object.source.as_ref(), "id": near.object.key,
                "anchor_llh": [near.anchor.lat(), near.anchor.lon(), near.anchor.height()],
                "distance_m": d2.sqrt(), "front": front.to_array(),
                "triangles": indices.len() / 3,
                "primitives": scene.buildings.primitives.iter().filter(|p| {
                    p.key.source == near.object.source && p.key.object == near.object.key
                }).count(),
                "world_hit_height_m": down
            }
        }))
    }
}

impl Flight {
    pub(crate) fn live_view(&self, fly: &FlyMode) -> View {
        if !fly.on {
            View::Player
        } else if self.jump.is_some() || self.reply.is_some() {
            View::Streaming
        } else if self.eye.is_none() {
            View::City
        } else if self.walker.is_some() {
            View::Walking
        } else if self.grounded {
            View::Ground
        } else {
            View::Flight
        }
    }

    pub(crate) fn live_stops(&self) -> usize {
        self.arrivals.len()
    }

    pub(crate) fn live_status(&self, fly: &FlyMode) -> Value {
        let mut result = json!({"view":self.live_view(fly)});
        if !self.arrivals.is_empty() {
            result["regional_stops"] = json!(self.live_stops());
        }
        if fly.on
            && let (Some(eye), Some(cut)) = (self.eye, self.active.as_ref())
        {
            let llh = |p: GeoPos| [p.lat(), p.lon(), p.height()];
            result["cell"] = json!(format!("{:016x}", cut.focus.raw()));
            result["objects"] = json!(cut.scene.objects.len());
            result["kit_groups"] = json!(cut.scene.buildings.objects.len());
            // A cancelled transfer can leave the committed surface resident
            // for immediate re-entry. Only a walker uses it for collision.
            let collision = self.walker.is_some() && cut.island.is_some();
            result["collision"] = json!(collision);
            result["collision_retained"] = json!(!collision && cut.island.is_some());
            if let Some(seats) = cut.seat_status(eye) {
                result["surveyed_benches"] = seats;
            }
            result["package_requested"] = json!(self.package_requested);
            result["package_revision"] = json!(cut.package_revision.map(|hash| {
                hash.iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            }));
            if cut.package_revision.is_some() {
                result["resident_geometry"] = json!(cut.resident_geometry());
                result["footway_ids"] = json!(cut.scene.surveyed_paths());
                result["arrival_llh"] = json!(self.arrivals.iter().find_map(|&(p, revision)| {
                    (Some(revision) == cut.package_revision).then(|| llh(p))
                }));
                result["yaw_rad"] = json!(fly.yaw);
                result["contact"] = json!(self.walker.as_ref().and_then(|w| cut.contact_status(w)));
            }
            result["eye_llh"] = json!(llh(eye));
            result["feet_llh"] = json!(self.walker.as_ref().map(|w| llh(w.position())));
        }
        result
    }
}

#[test]
fn planet_live_geometry_and_contact_follow_the_committed_island() -> anyhow::Result<()> {
    use super::{Frame, GeoFrame, tests};
    tests::with_canberra("live-contact", |path| {
        let opts = tests::region_options(path, false, "-35.278,149.1186,895")?;
        let grid = tests::grid();
        let mut fly = FlyMode::default();
        let mut flight = Flight::start(
            &opts, None, GeoFrame::new(Frame::sf(), 1., 1.), &mut fly, &grid,
        )?;
        let initial = flight.live_status(&fly);
        assert_eq!(initial["package_requested"], true);
        assert!(initial["package_revision"].is_string());
        let rows = initial["resident_geometry"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        for (row, key) in rows.iter().zip([37526819, 37526820, 215140864, 673018080]) {
            assert_eq!(row[0], "osm/way");
            assert_eq!(row[1], key);
            assert!(row[2].as_u64().unwrap() > 0);
        }
        assert!(initial["contact"].is_null());
        assert_eq!(initial["footway_ids"], json!([]));
        assert!(flight.key("KeyT"));
        tests::settle(&mut flight, &mut fly, &grid);
        let landed = flight.live_status(&fly);
        assert_eq!(landed["resident_geometry"], initial["resident_geometry"]);
        let contact = &landed["contact"];
        assert_eq!(contact["cell"], landed["cell"]);
        assert_eq!(contact["grounded"], true);
        assert!(["terrain", "solid"].iter().any(|&mask| {
            contact[mask]["gap_m"].as_f64().is_some_and(|gap| gap.abs() < 0.01)
        }));
        assert_eq!(contact["elevated_world_hit"]["kind"], "drawn_solid_mesh");
        assert!(contact["elevated_world_hit"]["above_terrain_m"].as_f64().unwrap() > 1.);
        assert!(flight.key("KeyT"));
        assert!(flight.live_status(&fly)["contact"].is_null());
        flight.city_view();
        assert!(flight.live_status(&fly).get("resident_geometry").is_none());
        Ok(())
    })
}
