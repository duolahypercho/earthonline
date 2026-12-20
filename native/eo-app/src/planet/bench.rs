//! Rigid benches from surveyed nodes in the same verified map as the kit.
//! No independent coordinate transform, render path or physics lifetime.
use super::{Catalog, ModelCook};
use anyhow::{Result, ensure};
use eo_assets::{
    cache,
    glb::CookedModel,
    region::{Exterior, GeneratedCollision, generated_revision},
};
use eo_data::{
    osm_buildings::Tags,
    planet::{
        Bounds, CellId, DETAIL_LEVEL, Ecef, GeoPos, LocalFrame, ObjectId, Placement, Resource, Stream,
    },
    tables::sha256_hex,
};
use eo_kit::{mesh::Sink, pcg::Geometry, pipeline::RungMesh};
use eo_landmarks::geometry::{MeshArrays, chamfered_rect_ring};
use eo_player::tuning::capsule;
use glam::{DMat3, DQuat, DVec3};
use std::{path::Path, sync::Arc};

pub(super) struct Bench {
    pub(super) key: u64,
    pub(super) survey: GeoPos,
    basis: [[f64; 3]; 3],
}

impl Bench {
    // Only the profile we can actually build. In particular, level zero
    // without the independent floor and survey tags is insufficient here.
    pub(super) fn surveyed(
        key: u64,
        lat: f64,
        lon: f64,
        tags: &Tags,
        frame: LocalFrame,
    ) -> Option<Self> {
        let required = [
            ("amenity", "bench"),
            ("access", "yes"),
            ("material", "wood"),
            ("backrest", "yes"),
            ("armrest", "no"),
            ("seats", "4"),
            ("level", "0"),
            ("addr:floor", "0"),
            ("source", "survey"),
        ];
        let survey = GeoPos::new(lat, lon, 0.)?;
        let bearing: f64 = tags.get("direction")?.parse().ok()?;
        if key == 0
            || !(-180.0..=180.).contains(&lon)
            || frame.world([0.; 3]).distance(survey.ecef()) > 2000.001
            || !(0.0..360.).contains(&bearing)
            || !required
                .iter()
                .all(|&(k, v)| tags.get(k).is_some_and(|t| t == v))
            || tags.keys().any(|k| {
                !(matches!(k.as_str(), "direction" | "check_date")
                    || required.iter().any(|&(name, _)| name == k))
            })
        {
            return None;
        }
        // OSM bearings are clockwise from true north. The bench faces +Z
        // in model space and the anchor frame is east, up, south.
        let (s, c) = bearing.to_radians().sin_cos();
        Some(Self {
            key,
            survey,
            basis: [[-c, 0., -s], [0., 1., 0.], [s, 0., -c]],
        })
    }

    fn anchor(&self, geoid: f64, mut sample: impl FnMut(GeoPos) -> Option<f64>) -> Option<GeoPos> {
        // Match the walk island and the rendered ground at still sea.
        let mut grade = |p| sample(p).filter(|&h| h > geoid + 0.01);
        let h = grade(self.survey)?;
        let anchor = GeoPos::new(self.survey.lat(), self.survey.lon(), h)?;
        let frame = LocalFrame::at(anchor);
        // The feet extend 120 mm into the ground. Refuse missing or steep
        // support instead of distorting furniture with a building foundation.
        for x in [-0.72, 0.72] {
            for z in [-0.16, 0.16] {
                let offset = [0, 1, 2].map(|i| self.basis[0][i] * x + self.basis[2][i] * z);
                let support = grade(frame.world(offset).geodetic()?)?;
                if (support - h).abs() > 0.08 {
                    return None;
                }
            }
        }
        Some(anchor)
    }
}

// Eight slats and eight frame members, each an octagonal prism.
const INDICES: usize = 16 * 8 * (2 + 2) * 3;

fn budget(placements: usize, indices: usize) -> usize {
    MAX_VISIBLE.min(256usize.saturating_sub(placements))
        .min(3_000_000usize.saturating_sub(indices) / INDICES)
}

// Preserve the walking leaf first. Across the seam, a large node number
// must not lose a seat to a distant bench in the same priority class.
const MAX_VISIBLE: usize = 32;
pub(super) const MAX_SURVEY: usize = 256;

struct Site {
    index: usize,
    key: u64,
    neighbour: bool,
    ground: Ecef,
    anchor: GeoPos,
    anchored: Ecef,
}

/// Re-evaluate only a crowded cut. No geography lookups, terrain samples,
/// model loads or allocations are needed on the playback thread.
pub(crate) struct Window {
    origin: Ecef,
    sites: Box<[Site]>,
    // Same tangent as the published collision island, including sites
    // excluded by spacing or the optional lighting prefix.
    bounds: Box<[SeatBounds]>,
    indices: [usize; MAX_VISIBLE],
    count: usize,
    limit: usize,
}

pub(crate) fn overlaps(a: Bounds, b: Bounds) -> bool {
    (0..3).all(|k| a.min[k] <= b.max[k] && b.min[k] <= a.max[k])
}

/// A bench's rigid local bounds, in the same tangent as the walker.
/// Keep the world box as a cheap broad phase, then test the rounded body
/// against the bench in its own frame.
pub(crate) struct SeatBounds {
    world: Bounds,
    local: Bounds,
    translation: DVec3,
    world_to_local: DMat3,
}

impl SeatBounds {
    fn new(placement: &Placement, frame: LocalFrame) -> Self {
        let pose = placement.in_frame(frame);
        Self {
            world: pose.bounds,
            local: placement.local_bounds,
            translation: DVec3::from_array(pose.translation),
            world_to_local: DMat3::from_cols_array_2d(&pose.basis).transpose(),
        }
    }

    pub(crate) fn contacts(&self, body: Bounds) -> bool {
        if !overlaps(self.world, body) {
            return false;
        }
        // Walker::contact_bounds_in includes the controller skin, and
        // extends the bottom by the sole-probe reach if grounded.
        let r = capsule::RADIUS_M + capsule::CONTROLLER_OFFSET_M;
        let center = (DVec3::from_array(body.min) + DVec3::from_array(body.max)) * 0.5;
        let local = |y| {
            self.world_to_local * (DVec3::new(center.x, y, center.z) - self.translation)
        };
        let bottom = local(body.min[1] + r);
        let top = local(body.max[1] - r);
        // The line between the sphere centers is vertical in the walker's
        // frame. In the seat's tangent the endpoint envelope is conservative
        // under the tiny relative tilt, and exact for parallel up axes.
        let gap = (DVec3::from_array(self.local.min) - bottom.max(top))
            .max(bottom.min(top) - DVec3::from_array(self.local.max))
            .max(DVec3::ZERO);
        gap.length_squared() <= r * r
    }
}

fn present(scene: &eo_render::planet::Scene, placement: &Placement) -> bool {
    scene.objects.iter().rev().any(|(old, _)| {
        old.object == placement.object
            && old.resource == placement.resource
            && old.anchor == placement.anchor
            && old.basis == placement.basis
    })
}

/// The lighting prefix may admit no furniture at all, or a different
/// package can own the destination. Keep the old island until contact ends.
pub(crate) fn lost_contact(
    current: &eo_render::planet::Scene,
    next: &eo_render::planet::Scene,
    capsule: Bounds,
) -> Option<Box<[SeatBounds]>> {
    // Retain every missing seat separately so the walker can cross
    // adjacent supports during one continuous contact.
    let missing: Box<[_]> = current.objects.iter().rev().filter_map(|(p, _)| {
        if p.resource.family.as_ref() != FAMILY || p.object.source.as_ref() != "osm/node"
            || present(next, p)
        {
            return None;
        }
        Some(SeatBounds::new(p, current.frame))
    }).collect();
    missing.iter().any(|b| b.contacts(capsule)).then_some(missing)
}

fn centre(eye: GeoPos) -> Ecef {
    GeoPos::new(eye.lat(), eye.lon(), 0.).unwrap().ecef()
}

impl Window {
    fn nearest(&self, eye: Ecef, limit: usize, pinned: &[bool]) -> ([usize; MAX_VISIBLE], usize) {
        let mut order = [(0u8, 0u64, 0u64, 0u16); MAX_SURVEY];
        for (i, s) in self.sites.iter().enumerate() {
            let priority = if pinned.get(i) == Some(&true) { 0 } else { 1 + s.neighbour as u8 };
            order[i] = (priority, s.ground.distance(eye).to_bits(), s.key, i as u16);
        }
        let order = &mut order[..self.sites.len()];
        order.sort_unstable();
        let mut picked = [0usize; MAX_VISIBLE];
        let mut n = 0;
        for &(_, _, _, i) in order.iter() {
            if n == limit { break; }
            let index = i as usize;
            let here = self.sites[index].anchored;
            if picked[..n].iter().all(|&j| self.sites[j].anchored.distance(here) >= 2.08) {
                picked[n] = index;
                n += 1;
            }
        }
        (picked, n)
    }

    #[cfg(test)]
    fn chosen(&self) -> impl Iterator<Item = &Site> {
        self.indices[..self.count].iter().map(|&i| &self.sites[i])
    }

    /// The lighting budget may retain a shorter prefix than the exterior
    /// budget. Use exactly the drawn count as the collision and ranking limit.
    pub(crate) fn retained(mut self, n: usize) -> Option<Arc<Self>> {
        assert!(n <= self.count);
        if n < self.count { self.limit = n; }
        self.count = n;
        // A crossing may have deferred every seat near the walker. Keep
        // watching that window unless the actual lighting cap was zero.
        (self.limit > 0 && n < self.sites.len()).then(|| Arc::new(self))
    }

    /// Hold this cut while a swap could put a bench into the capsule or
    /// retire one underfoot. A recook may change the lighting prefix, so
    /// check all surveyed candidates (at most MAX_SURVEY) before queuing.
    pub(crate) fn occupied(&self, clearance: Bounds) -> bool {
        self.bounds.iter().any(|b| b.contacts(clearance))
    }

    pub(crate) fn current(&self, eye: GeoPos) -> bool {
        let eye = centre(eye);
        // Avoid an entire regional rebuild for footfall jitter at a bisector.
        if self.origin.distance(eye) < 0.5 { return true; }
        let (next, n) = self.nearest(eye, self.limit, &[]);
        n == self.count && next[..n].iter().all(|i| self.indices[..n].contains(i))
    }
}

fn select(
    benches: &[Bench],
    eye: GeoPos,
    limit: usize,
    geoid: f64,
    sample: impl Fn(GeoPos) -> Option<f64>,
) -> Window {
    let focus = CellId::at(eye, DETAIL_LEVEL);
    let mut window = Window {
        origin: centre(eye),
        bounds: Box::default(),
        sites: benches.iter().enumerate().filter_map(|(index, b)| {
            let anchor = b.anchor(geoid, &sample)?;
            Some(Site {
                index,
                key: b.key,
                neighbour: CellId::at(b.survey, DETAIL_LEVEL) != focus,
                ground: b.survey.ecef(),
                anchor,
                anchored: anchor.ecef(),
            })
        }).collect(),
        indices: [0; MAX_VISIBLE],
        count: 0,
        limit,
    };
    (window.indices, window.count) = window.nearest(window.origin, limit, &[]);
    window
}

fn rail(out: &mut Sink, center: [f64; 3], size: [f64; 3], rotation: DQuat) {
    let mut mesh = MeshArrays::new("bench");
    let [a, b, c] = size.map(|d| d / 2.);
    let ring = chamfered_rect_ring(0., 0., a, c, 0.004, 0.);
    mesh.prism(&ring, -b, b, [1.; 3], true, true);
    let offset = out.positions.len() as u32;
    for (p, n) in mesh
        .positions
        .chunks_exact(3)
        .zip(mesh.normals.chunks_exact(3))
    {
        let p = DVec3::from_slice(p);
        let mut n = DVec3::from_slice(n);
        if n.x.abs() > 0.5 && n.z.abs() > 0.5 {
            n = if p.x.abs() > a - 0.001 {
                DVec3::X * n.x.signum()
            } else {
                DVec3::Z * n.z.signum()
            };
        }
        out.positions
            .push((rotation * p + DVec3::from(center)).to_array());
        out.normals.push((rotation * n).as_vec3().to_array());
    }
    out.indices.extend(mesh.indices.iter().map(|i| i + offset));
}

const PAINT: [u32; 2] = [0x7d4c32, 0x2b3236];
pub(crate) const FAMILY: &str = "kit:bench-wood-four";

// Dimensions follow scripts/blender-landmarks/build_city_heroes.py,
// build_dolores_park_bench. Use its 1.92 m wood profile with no armrests.
// The frame and finish are kit defaults, not surveyed Berlin details.
fn model(cook: &ModelCook) -> Result<CookedModel> {
    let mut wood = Sink::default();
    let mut steel = Sink::default();
    let along = DQuat::from_rotation_z(-std::f64::consts::FRAC_PI_2);
    let rake = DQuat::from_rotation_x(-14f64.to_radians());
    for i in -2..=2 {
        rail(
            &mut wood,
            [0., 0.435, 0.03 + i as f64 * 0.085],
            [0.036, 1.92, 0.072],
            along,
        );
    }
    for i in 0..3 {
        rail(
            &mut wood,
            [0., 0.585 + i as f64 * 0.12, -0.195 - i as f64 * 0.03],
            [0.082, 1.92, 0.030],
            rake * along,
        );
    }
    for x in [-0.72, 0.72] {
        for z in [-0.16, 0.16] {
            rail(
                &mut steel,
                [x, 0.13, z],
                [0.05, 0.50, 0.05],
                DQuat::IDENTITY,
            );
        }
        rail(
            &mut steel,
            [x, 0.394, 0.],
            [0.06, 0.45, 0.05],
            DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2),
        );
        rail(&mut steel, [x, 0.615, -0.235], [0.05, 0.46, 0.05], rake);
    }
    let mesh = RungMesh {
        groups: vec![
            ("wood-siding".into(), Some(PAINT[0]), wood),
            ("painted-steel".into(), Some(PAINT[1]), steel),
        ],
        clamped_vertices: 0,
        glow: vec![],
        letters: vec![],
    };
    // All triangles collide. Reconstruct those indices identically after
    // cache reads below. The producer emits metre UV0 via the kit adapter.
    let bounds = Bounds::from_points(
        mesh.groups
            .iter()
            .flat_map(|g| g.2.positions.iter().copied()),
    )
    .unwrap();
    Ok(cook
        .adapt(&Geometry {
            source: FAMILY.into(),
            key: 1,
            origin: [0.; 3],
            local_bounds: [bounds.min, bounds.max],
            revision: producer(),
            mesh,
            parts: vec![],
        })?
        .model)
}

fn producer() -> [u8; 32] {
    eo_data::tables::sha256(
        concat!(
            include_str!("bench.rs"),
            include_str!("model.rs"),
            include_str!("../../../eo-landmarks/src/geometry.rs")
        )
        .as_bytes(),
    )
}

pub(crate) fn pin() -> Result<String> {
    Ok(sha256_hex(&cache::encode(&model(&ModelCook::new()?)?)))
}

fn load(cook: &ModelCook, pin: &str, cache_dir: Option<&Path>) -> Result<Arc<CookedModel>> {
    let pin = pin.to_ascii_lowercase();
    let source = sha256_hex(
        &[
            &producer()[..],
            eo_kit::KIT_SOURCE_HASH.as_bytes(),
            pin.as_bytes(),
        ]
        .concat(),
    );
    let path = cache_dir.map(|dir| cache::model_path(dir, &source));
    let matches =
        |m: &CookedModel| m.indices.len() == INDICES && sha256_hex(&cache::encode(m)) == pin;
    if let Some(path) = &path
        && let Ok(m) = cache::read(path, &source)
        && matches(&m)
    {
        return Ok(Arc::new(m));
    }
    let m = model(cook)?;
    ensure!(matches(&m), "stale regional bench model");
    if let Some(path) = path
        && let Err(e) = cache::write(&path, &m, &source)
    {
        eprintln!("planet bench cache: {e}");
    }
    Ok(Arc::new(m))
}

impl Catalog {
    pub(crate) fn append_benches(
        &self,
        stream: &Stream,
        eye: GeoPos,
        pin: &str,
        cache_dir: Option<&Path>,
        previous: &[Exterior],
        models: &mut Vec<Exterior>,
        clearance: Option<(Bounds, &eo_render::planet::Scene)>,
    ) -> Result<Option<Window>> {
        let limit = budget(
            models.len(),
            models.iter().map(|e| e.model.indices.len()).sum(),
        );
        if limit == 0 || self.benches.is_empty() {
            return Ok(None);
        }
        let mut sites = select(&self.benches, eye, limit, stream.store().geoid_m(), |p| {
            stream.detail_surface(p)?.geodetic().map(|p| p.height())
        });
        if sites.count == 0 {
            return Ok(None);
        }
        let (model, collision, resource) = if let Some(old) = previous.iter().find(|e| {
            e.placement.resource.family.as_ref() == FAMILY
                && e.placement.object.source.as_ref() == "osm/node"
        }) {
            (
                old.model.clone(),
                old.collision.as_ref().unwrap().clone(),
                old.placement.resource.clone(),
            )
        } else {
            let m = load(&self.models, pin, cache_dir)?;
            let collision = Arc::new(GeneratedCollision {
                producer_revision: producer(),
                origin: [0.; 3],
                indices: m.indices.clone().into_boxed_slice(),
                kit_paint: PAINT.into(),
            });
            let resource = Resource {
                family: FAMILY.into(),
                revision: generated_revision(&m),
            };
            (m, collision, resource)
        };
        let source: Arc<str> = "osm/node".into();
        let placement = |site: &Site| {
            let b = &self.benches[site.index];
            Placement {
                object: ObjectId {
                    source: source.clone(),
                    key: b.key,
                },
                resource: resource.clone(),
                survey: Some(b.survey),
                anchor: site.anchor,
                basis: b.basis,
                local_bounds: Bounds {
                    min: model.min.map(f64::from),
                    max: model.max.map(f64::from),
                },
            }
        };
        let frame = LocalFrame::at(GeoPos::new(eye.lat(), eye.lon(), 0.).unwrap());
        sites.bounds = sites.sites.iter().map(|s| SeatBounds::new(&placement(s), frame)).collect();
        // A bench can straddle a leaf boundary. Rank an existing contact
        // before owner priority, spacing and both budgets. Only the displayed
        // cut proves residency after cancellation, never the worker cache.
        let mut pinned = [false; MAX_SURVEY];
        if let Some((capsule, scene)) = clearance {
            for (i, bounds) in sites.bounds.iter().enumerate() {
                pinned[i] = bounds.contacts(capsule) && present(scene, &placement(&sites.sites[i]));
            }
            if pinned[..sites.sites.len()].contains(&true) {
                (sites.indices, sites.count) = sites.nearest(sites.origin, limit, &pinned);
            }
        }
        // Remove conflicting arrivals before lighting and collision see
        // the same ordered prefix.
        let count = sites.count;
        sites.count = 0;
        for i in 0..count {
            let index = sites.indices[i];
            let placement = placement(&sites.sites[index]);
            if let Some((capsule, _)) = clearance
                && sites.bounds[index].contacts(capsule)
                && !pinned[index]
            {
                continue;
            }
            sites.indices[sites.count] = index;
            sites.count += 1;
            models.push(Exterior::rigid(placement, model.clone(), collision.clone()));
        }
        Ok(Some(sites))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn bench(key: u64, survey: GeoPos) -> Bench {
        Bench {
            key,
            survey,
            basis: glam::DMat3::IDENTITY.to_cols_array_2d(),
        }
    }

    #[test]
    fn planet_furniture_rejects_wet_or_partial_ground() {
        let seat = bench(1, GeoPos::new(52.52, 13.4055, 0.).unwrap());
        let geoid = 17.;
        assert!(seat.anchor(geoid, |_| Some(geoid + 0.011)).is_some());
        for i in 0..5 {
            for bad in [None, Some(geoid), Some(geoid + 0.01), Some(geoid + 0.15)] {
                let mut samples = [Some(geoid + 0.025); 5];
                samples[i] = bad;
                let mut readings = samples.into_iter();
                assert!(
                    seat.anchor(geoid, |_| readings.next().unwrap()).is_none(),
                    "sample {i} was {bad:?}"
                );
            }
        }
    }

    #[test]
    fn planet_furniture_prioritizes_owner_then_distance_across_a_rebase() {
        assert_eq!(budget(256, 0), 0);
        assert_eq!(budget(1, 3_000_000 - INDICES + 1), 0);
        assert_eq!(budget(1, 3_000_000 - INDICES), 1);
        let west = CellId::from_xy(0, DETAIL_LEVEL, 32768, 32768).unwrap();
        let east = west.across(eo_data::planet::Edge::MaxU).0;
        let mut sites = vec![];
        for i in 0..34 {
            let col = i % 6;
            let row = i / 6;
            sites.push(bench(
                i + 1,
                west.point([0.12 + 0.075 * col as f64, 0.2 + 0.1 * row as f64]),
            ));
        }
        sites.push(bench(1000, west.point([0.92, 0.5])));
        sites.push(bench(1001, east.point([0.04, 0.5])));
        let chosen = |seats: &[Bench], p| {
            select(seats, p, budget(1, 0), 0., |_| Some(2.))
                .chosen()
                .map(|b| b.key)
                .collect::<Vec<_>>()
        };
        let left = west.point([0.99, 0.5]);
        let right = east.point([0.01, 0.5]);
        let before = chosen(&sites, left);
        assert_eq!(before.len(), 32);
        assert_eq!(before[0], 1000);
        assert!(!before.contains(&1001));
        let after = chosen(&sites, right);
        assert_eq!(after.len(), 32);
        assert_eq!(&after[..2], &[1001, 1000]);
        sites.reverse();
        assert_eq!(chosen(&sites, right), after);
    }

    #[test]
    fn planet_furniture_follows_a_walk_inside_a_crowded_cell() {
        let cell = CellId::from_xy(0, DETAIL_LEVEL, 32768, 32768).unwrap();
        let from = cell.point([0.15, 0.2]);
        let to = cell.point([0.9, 0.8]);
        let mut sites: Vec<_> = (0..32).map(|i| {
            let x = 0.13 + (i % 8) as f64 * 0.06;
            let z = 0.2 + (i / 8) as f64 * 0.09;
            bench(i, cell.point([x, z]))
        }).collect();
        sites.push(bench(82, to));
        let at = |p| select(&sites, p, budget(1, 0), 0., |_| Some(2.));
        let a = at(from);
        assert_eq!(a.count, 32);
        assert!(!a.chosen().any(|b| b.key == 82));
        let window = a.retained(32).unwrap();
        // Vertical flight does not change a ground-distance ranking.
        assert!(window.current(GeoPos::new(from.lat(), from.lon(), 512.).unwrap()));
        assert!(window.current(cell.point([0.15001, 0.2])));
        assert!(!window.current(to));
        let b = at(to);
        assert_eq!(b.chosen().next().unwrap().key, 82);
        assert!(b.retained(32).unwrap().current(to));

        // Even below the exterior cap, a trace budget can trim a tail.
        let seats = |p| select(&sites[31..], p, 32, 0., |_| Some(2.));
        assert!(seats(from).retained(2).is_none());
        assert!(!seats(from).retained(1).unwrap().current(to));
        assert!(seats(from).retained(0).is_none());
    }

    #[test]
    fn planet_furniture_requires_surveyed_public_ground_nodes() -> Result<()> {
        let frame = LocalFrame::at(GeoPos::new(52.52, 13.4055, 0.).unwrap());
        let mut node = json!({"type":"node","id":10,"lat":52.52,"lon":13.4055,"tags":{
            "amenity":"bench","level":"0","addr:floor":"0","seats":"4","access":"yes",
            "material":"wood","direction":"90","source":"survey","armrest":"no","backrest":"yes"}});
        let read = |node: &serde_json::Value| {
            let bytes = serde_json::to_vec(&json!({"elements":[node]}))?;
            super::super::footways::survey(&bytes, frame, false, true)
        };
        let (_, records) = read(&node)?;
        assert_eq!(records.len(), 1);
        assert!((DVec3::from(records[0].basis[2]) - DVec3::X).length() < 1e-10);
        for (k, v) in [
            ("level", "1"),
            ("level", "-1"),
            ("layer", "-1"),
            ("addr:floor", "1"),
            ("direction", "NaN"),
            ("direction", "360"),
            ("direction", "20;90"),
            ("access", "no"),
            ("seats", "40"),
            ("location", "underground"),
            ("material", "stone"),
            ("bridge", "yes"),
            ("tunnel", "yes"),
            ("indoor", "yes"),
            ("armrest", "yes"),
        ] {
            let mut bad = node.clone();
            bad["tags"][k] = json!(v);
            assert!(read(&bad)?.1.is_empty(), "{k}={v}");
        }
        node["tags"].as_object_mut().unwrap().remove("level");
        assert!(read(&node)?.1.is_empty());
        Ok(())
    }

    #[test]
    fn planet_furniture_pins_rigid_geometry_and_metre_uvs() -> Result<()> {
        let cook = ModelCook::new()?;
        let m = load(&cook, &pin()?.to_ascii_uppercase(), None)?;
        assert_eq!(m.indices.len(), INDICES);
        assert!(load(&cook, &"0".repeat(64), None).is_err());
        assert_eq!(m.parts.len(), 2);
        for t in m.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| glam::Vec2::from(m.uv0[t[i] as usize]));
            assert!((b - a).perp_dot(c - a).abs() > 1e-9);
        }
        assert!(
            m.normals
                .iter()
                .all(|&n| (eo_assets::glb::unpack_normal(n).length() - 1.).abs() < 0.01)
        );
        assert!((m.max[0] - m.min[0] - 1.92).abs() < 1e-5);
        Ok(())
    }
}
