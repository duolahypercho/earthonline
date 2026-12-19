//! Lights for modular underground platforms. Embarcadero already owns
//! calibrated tubes and separate boxes for its three levels in station.rs.
use super::{GpuAgent, Library, Line, Network, PlatformFit, geo, rail};
use eo_render::{
    Renderer,
    interior_volumes::{
        IV_MICRO_AO, IV_PARALLAX_PROBE, IV_SEAL_SKY, IV_SEAL_SUN, IV_TUBE_SPEC, InteriorVolume,
    },
    probe_grid::InteriorProbe,
    shop_lights::{GpuShopLight, INTERIOR_TUBE_Z_KIND, interior_practical},
    wgpu,
};
use glam::{Quat, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Default)]
pub(crate) struct StationLighting {
    pub(crate) volumes: Vec<InteriorVolume>,
    pub(crate) probes: Vec<InteriorProbe>,
    pub(crate) lights: Vec<GpuShopLight>,
}

// The platform edge row carries the fill for one bay. Read its emitting
// faces once per hall mesh. The Mission's inset fluorescents, Chinatown
// vault and Market Street ceiling use different heights and colours.
#[derive(Clone, Copy)]
struct Hall {
    lamp: Vec3,
    colour: Vec3,
    wall: f32,
    roof: f32,
}

fn hall(lib: &Library, model: u32, edge: f32) -> Option<Hall> {
    let mesh = lib
        .meshes
        .get(lib.models.get(model as usize)?.meshes[0] as usize)?;
    let start = mesh.first_index as usize;
    let indices = lib.indices.get(start..start + mesh.index_count as usize)?;
    let mut wall = 0_f32;
    let mut roof = 0_f32;
    let mut faces = Vec::new();
    for tri in indices.chunks_exact(3) {
        let vertex = |i: usize| &lib.vertices[mesh.base_vertex as usize + tri[i] as usize];
        let v = vertex(0);
        let p = Vec3::from(v.pos);
        wall = wall.min(p.x);
        roof = roof.max(p.y);
        if v.normal[1] > -120 || p.y < 3.5 {
            continue;
        }
        let light = lib.materials[(v.tag & 0xffff) as usize].emissive;
        let colour = Vec3::new(light[0], light[1], light[2]);
        if colour.min_element() <= 0. {
            continue;
        }
        let b = Vec3::from(vertex(1).pos);
        let c = Vec3::from(vertex(2).pos);
        let centre = (p + b + c) / 3.;
        if centre.x >= edge - geo::WARNING {
            faces.push((centre, colour, (b - p).cross(c - p).length()));
        }
    }
    let first = faces.iter().map(|(p, _, _)| p.x).reduce(f32::min)?;
    let (mut lamp, mut colour, mut weight) = (Vec3::ZERO, Vec3::ZERO, 0.);
    for (p, rgb, area) in faces {
        if p.x <= first + geo::WARNING {
            lamp += p * area;
            colour += rgb * area;
            weight += area;
        }
    }
    if weight <= 0. {
        return None;
    }
    // Match interior_practical's unit luminance convention.
    let luminance = colour.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    Some(Hall {
        lamp: lamp / weight,
        colour: colour / luminance,
        wall,
        roof,
    })
}

struct Bay {
    centre: Vec3,
    axis: Vec3,
    corners: [Vec3; 8],
    light: GpuShopLight,
}

impl Bay {
    fn new(module: GpuAgent, fit: PlatformFit, back: f32, hall: Hall) -> Self {
        let centre = Vec3::from(module.pos);
        let rotation = Quat::from_array(module.rot);
        let axis = rotation * Vec3::Z;
        let length = module.steer * geo::LENGTH;
        let lamp = centre
            + rotation
                * Vec3::new(
                    fit.position(hall.lamp.x),
                    hall.lamp.y - 0.04,
                    hall.lamp.z * module.steer,
                );
        // The volume basis follows the platform. All of the edge
        // diffusers run along its local Z, including diagonal stations.
        let kind = INTERIOR_TUBE_Z_KIND;
        // Embarcadero's platform tubes supply 600 cd per six metres.
        // Preserve output per metre through curves and short end modules.
        let light = interior_practical(
            lamp.to_array(),
            (-rotation.mul_vec3(Vec3::Y)).to_array(),
            hall.colour.to_array(),
            600. * length / 6.,
            7.8,
            (length * 0.5).min(2.05),
            kind,
            false,
        );
        let corners = std::array::from_fn(|k| {
            let x = if k & 1 == 0 {
                hall.wall
            } else {
                fit.position(back)
            };
            let y = if k & 2 == 0 { -0.20 } else { hall.roof };
            let z = if k & 4 == 0 {
                -length * 0.5
            } else {
                length * 0.5
            };
            centre + rotation * Vec3::new(x, y, z)
        });
        Self {
            centre,
            axis,
            corners,
            light,
        }
    }
}

impl StationLighting {
    fn add(&mut self, bays: &[Bay]) {
        let Some(first) = bays.first() else { return };
        // One oriented seal per physical level, enclosing both boarding
        // faces. Project the actual curved and graded module corners.
        let along = bays
            .iter()
            .map(|b| b.axis * b.axis.dot(first.axis).signum())
            .sum::<Vec3>();
        let z = Vec3::new(along.x, 0., along.z).normalize_or(Vec3::Z);
        let x = Vec3::Y.cross(z);
        let mut low = Vec3::splat(f32::INFINITY);
        let mut high = -low;
        let mut min = low;
        let mut max = high;
        for p in bays.iter().flat_map(|b| b.corners) {
            min = min.min(p);
            max = max.max(p);
            let local = Vec3::new(p.dot(x), p.y, p.dot(z));
            low = low.min(local);
            high = high.max(local);
        }
        let xz = |v: Vec3| [v.x as f64, v.z as f64];
        let flags = IV_SEAL_SKY | IV_SEAL_SUN | IV_MICRO_AO | IV_TUBE_SPEC | IV_PARALLAX_PROBE;
        let Some(volume) = InteriorVolume::from_basis(
            xz(x * low.x + z * low.z),
            xz(x),
            xz(z),
            [(high.x - low.x) as f64, (high.z - low.z) as f64],
            low.y as f64,
            high.y as f64,
            flags,
        ) else {
            return;
        };
        // Preserve the existing underground exposure and bounce floor.
        // Slot -1 lets the shared probe grid assign a resident cube nearby.
        self.volumes.push(
            volume
                .with_portal_fade(2.4)
                .with_ambient_floor([0.48, 0.60, 0.80], 0.01)
                .with_exposure_target(0.87055)
                .with_probe_box(min.to_array(), max.to_array(), -1.),
        );
        let centre = (min + max) * 0.5;
        let middle = bays
            .iter()
            .min_by(|a, b| {
                a.centre
                    .distance_squared(centre)
                    .total_cmp(&b.centre.distance_squared(centre))
            })
            .unwrap();
        // Capture over the platform edge, clear of rolling stock, island
        // columns and the overhead diffusers even with a stopped train.
        let mut eye = Vec3::from(middle.light.pos);
        eye.y = middle.centre.y + 2.65;
        self.probes.push(InteriorProbe {
            pos: eye.to_array(),
            box_min: min.to_array(),
            box_max: max.to_array(),
            radius_m: (high.z - low.z) * 0.5,
        });
        self.lights.extend(bays.iter().map(|b| b.light));
    }
}

impl Line {
    fn lit_bays(&self, i: usize, hall: Hall, out: &mut Vec<Bay>) {
        let centre = self.service.calls[i].distance;
        let span = self.span(i);
        let [edge, _, width] = geo::platform(self.tier() == 0, false);
        let mut modules = vec![];
        for (index, ends) in self.path.d.windows(2).enumerate() {
            if ends[1] <= centre - span
                || ends[0] >= centre + span
                || !self.path.underground(ends[0])
                || !self.path.underground(ends[1])
            {
                continue;
            }
            // Reuse the exact subdivision, side, local grade and bends of
            // the drawn station. No riders, street tiles or scene uploads.
            modules.clear();
            self.modules(index, &mut modules, None);
            for &module in &modules {
                if module.clip & 255 == rail::MODULE && module.anim == 2. {
                    out.push(Bay::new(module, self.platform_fits[i], edge + width, hall));
                }
            }
        }
    }
}

impl Network {
    pub(crate) fn station_lighting(&self, lib: &Library) -> StationLighting {
        let mut shapes = HashMap::new();
        let mut seen = HashSet::new();
        let mut levels = BTreeMap::<_, Vec<Bay>>::new();
        for line in &self.lines {
            let tier = line.tier();
            if tier == 2 {
                continue;
            }
            for (i, stop) in line.r.stops.iter().enumerate() {
                let name = stop.name.as_str();
                if name == "Embarcadero"
                    || !line.path.underground(line.service.calls[i].distance)
                    || !seen.insert((tier, name, line.r.direction))
                {
                    continue;
                }
                // J/K/L/M/N share the Market Street way. Each physical
                // platform face has one fixture row, not one per service.
                let model = line.models.station_hall(name, &line.r.line);
                let shape = shapes
                    .entry(model)
                    .or_insert_with(|| hall(lib, model, geo::platform(tier == 0, false)[0]));
                if let Some(shape) = *shape {
                    line.lit_bays(i, shape, levels.entry((tier, name)).or_default());
                }
            }
        }
        let mut result = StationLighting::default();
        for bays in levels.values() {
            result.add(bays);
        }
        result
    }

    pub(crate) fn install_station_lighting(
        &self,
        lib: &Library,
        queue: &wgpu::Queue,
        renderer: &Renderer,
    ) {
        let look = &renderer.look.options;
        if !(look.rail_cinema && look.rail_lighting && look.interior_volumes) {
            return;
        }
        let data = self.station_lighting(lib);
        renderer.set_rail_stations(queue, &data.volumes, &data.lights);
        renderer.add_interior_probes(&data.probes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trains::{Datum, Ground, routes};

    #[test]
    fn train_station_lighting_follows_both_tracks_without_repeating_the_market_street_trunk() {
        let mut lib = Library::default();
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let models = rail::install(&mut lib, &root, None, true).unwrap();
        let deck = eo_landmarks::subway_deck::build_on_terrain(
            eo_landmarks::subway::station("Embarcadero").unwrap(),
            eo_landmarks::subway::dimensions().unwrap(),
            &|_, _| 0.,
        )
        .unwrap();
        let mut network = Network::from_routes(
            &mut lib,
            Ground::Flat,
            models,
            routes().unwrap(),
            &Datum::from_deck(&deck),
            None,
            true,
        )
        .unwrap();
        let data = network.station_lighting(&lib);
        eprintln!(
            "underground rail: {} volumes, {} probes, {} practicals",
            data.volumes.len(),
            data.probes.len(),
            data.lights.len()
        );
        let mut levels = HashSet::new();
        for line in &network.lines {
            for (i, stop) in line.r.stops.iter().enumerate() {
                let d = line.service.calls[i].distance;
                if line.tier() == 2 || !line.path.underground(d) {
                    continue;
                }
                let eye = line.point(d).as_vec3() + Vec3::Y * 2.4;
                let covered = data.volumes.iter().any(|v| v.contains(eye.to_array()));
                if stop.name == "Embarcadero" {
                    assert!(!covered);
                    assert!(
                        data.lights
                            .iter()
                            .all(|l| eye.distance(Vec3::from(l.pos)) > l.range)
                    );
                    continue;
                }
                assert!(covered, "no room at {} {}", line.r.line, stop.name);
                assert!(
                    data.lights
                        .iter()
                        .any(|l| eye.distance(Vec3::from(l.pos)) < l.range),
                    "no practical near {} {}",
                    line.r.line,
                    stop.name
                );
                levels.insert((line.tier(), stop.name.as_str()));
            }
        }
        assert!(levels.contains(&(0, "16th Street Mission")));
        assert_eq!(data.volumes.len(), levels.len());
        assert_eq!(data.probes.len(), levels.len());
        for (v, p) in data.volumes.iter().zip(&data.probes) {
            assert!(v.contains(p.pos));
            assert_eq!(
                v.flags() & (IV_SEAL_SKY | IV_SEAL_SUN),
                IV_SEAL_SKY | IV_SEAL_SUN
            );
        }
        for l in &data.lights {
            assert!(l.candela > 0. && l.dir[1] < -0.9);
            assert_eq!(l.kind, INTERIOR_TUBE_Z_KIND);
            assert!(data.volumes.iter().any(|v| v.contains(l.pos)));
            assert!(!eo_render::shop_lights::is_shadowed_interior(l));
        }
        // Removing parallel service records must not dim the shared way.
        network
            .lines
            .retain(|l| matches!(l.r.line.as_str(), "BART" | "J" | "K" | "T"));
        let one = network.station_lighting(&lib);
        assert_eq!(data.probes, one.probes);
        assert_eq!(data.lights, one.lights);
    }
}
