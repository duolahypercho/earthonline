//! Read a surveyed block during native load or an isolated replay. This
//! format contains physical geometry and addresses, never paths for actors.
//! The authoritative Registry and LoadedProperty stay with the running save.
use super::{
    Action, Address, Destination, Registry, Space, Survey,
    cook::{Inputs, LocalGrid},
    door::Door,
    ground::{Ground, Site},
    mesh::Point,
    perception::{Cue, Kind, Occluder},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::Value;
use std::{collections::BTreeMap, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Opening {
    leaf: Point,
    hinge: Point,
    swing: f64,
}
#[derive(Deserialize)]
struct Place {
    building: String,
    place: u32,
    entry_index: u32,
    template: String,
    normal: [f64; 2],
    address: [f64; 2],
    opening: Opening,
}
#[derive(Deserialize)]
struct Neighbour {
    building: String,
    ring: Vec<[f64; 2]>,
}
#[derive(Deserialize)]
struct Block {
    id: String,
    kind: String,
    source: String,
    footprint: Vec<[f64; 2]>,
    y: [f64; 2],
    #[serde(default)]
    category: Option<Value>,
    #[serde(default)]
    placement: Option<Value>,
}
#[derive(Deserialize)]
struct Barriers {
    schema: u32,
    building: String,
    building_index: u32,
    floor_y: f64,
    obstacles: Vec<Block>,
    moving: Vec<Block>,
    coverage: Value,
}
#[derive(Clone, Debug)]
pub struct Station {
    pub address: Address,
    pub stand: Point,
    pub face: Point,
}
pub struct Map {
    pub survey: Arc<Survey>,
    pub ground: Ground,
    pub place: u32,
    pub grid: LocalGrid,
    pub frontage: u32,
    pub address: [f64; 2],
    pub door: Door,
    pub doorsign: Point,
    pub labels: BTreeMap<u64, String>,
    pub shapes: BTreeMap<u64, Vec<String>>,
    pub pins: Vec<Option<u32>>,
    pub edges: usize,
    pub obstructed: usize,
}
#[derive(Clone, Copy)]
pub struct Parameters {
    pub radius: f64,
    pub standing: f64,
    pub step: f64,
    pub extent: [f64; 4],
}
impl Default for Parameters {
    fn default() -> Self {
        Self {
            radius: 0.30,
            standing: 1.84,
            step: 0.30,
            extent: [-29., -17., 29., 14.],
        }
    }
}
fn file<T: DeserializeOwned>(dir: &Path, name: &str) -> Result<T> {
    let p = dir.join(name);
    Ok(serde_json::from_slice(
        &std::fs::read(&p).with_context(|| format!("missing {}", p.display()))?,
    )
    .with_context(|| format!("unreadable {}", p.display()))?)
}
fn area(points: &[[f64; 2]]) -> [f64; 2] {
    let mut sum = [0.; 2];
    for p in points {
        sum[0] += p[0];
        sum[1] += p[1];
    }
    sum.map(|c| c / points.len() as f64)
}
fn readable(v: &Value) -> String {
    v.as_str()
        .map(str::to_string)
        .unwrap_or_else(|| v.to_string())
}
impl Map {
    /// All pins are independently surveyed, e.g. measured approach positions.
    /// Destinations are chosen by the caller after resolving an actual intent.
    pub fn load(
        dir: &Path,
        registry: &Registry,
        revision: u64,
        pins: &[Point],
        params: Parameters,
    ) -> Result<Self> {
        let building: Place = file(dir, "site.json")?;
        let site: Site = file(dir, "site.json")?;
        let barriers: Barriers = file(dir, "obstacles.json")?;
        let neighbors: Vec<Neighbour> = file(dir, "neighbors.json")?;
        let threshold: Value = file(dir, "threshold.json")?;
        ensure!(
            threshold["failures"].as_array().is_some_and(Vec::is_empty),
            "rejected threshold"
        );
        ensure!(
            barriers.schema == 1
                && barriers.building == building.building
                && barriers.building_index == building.entry_index
                && (site.floor - barriers.floor_y).abs() < 1e-5
                && barriers.coverage["street_props"]["mode"] != "disabled",
            "survey or street collision not available"
        );
        let space = |a: Address| -> Result<Space> {
            let node = registry
                .node(&a)
                .with_context(|| format!("unknown observed room {a:?}"))?;
            ensure!(
                node.plan.as_ref() == Some(&building.template),
                "changed room template"
            );
            Ok(Space {
                address: a,
                source: node.witness(),
            })
        };
        let spaces = site
            .rooms
            .iter()
            .map(|r| {
                space(Address {
                    building: building.building.clone(),
                    level: Some(0),
                    room: Some(r.id.clone()),
                    ..Default::default()
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let gate = Door {
            id: 1,
            centre: building.opening.leaf,
            hinge: building.opening.hinge,
            half: site.opening.half,
            swing: building.opening.swing,
            yaw: site.opening.orientation,
            sill: site.sill,
            outward: building.normal,
        };
        gate.validate()?;
        let grid = LocalGrid {
            origin: site.opening.mid,
            forward: building.normal,
            step: params.step,
            extent: params.extent,
        };
        let mut at = gate.centre;
        at[1] = site.sill + 1.48;
        at[0] += gate.outward[0] * (gate.half[2] + 0.03);
        at[2] += gate.outward[1] * (gate.half[2] + 0.03);
        let mut cues = vec![Cue {
            id: gate.id,
            kind: Kind::Entrance,
            at,
        }];
        let mut labels = BTreeMap::from([(gate.id, format!("entrance {}", building.building))]);
        let mut shapes = BTreeMap::<u64, Vec<String>>::new();
        let mut identities = BTreeMap::<String, u64>::new();
        let mut structure = vec![];
        let mut discoverable = vec![];
        let mut next = 2;
        for n in neighbors {
            ensure!(
                n.building != building.building,
                "self-blocking neighbour record"
            );
            if n.ring.len() >= 3 {
                structure.push(Occluder {
                    id: next,
                    ring: n.ring,
                    y: [-1e6, 1e6],
                });
                next += 1;
            }
        }
        let mut has_leaf = false;
        for b in barriers.obstacles.into_iter().chain(barriers.moving) {
            if b.source == "entry.leaf" {
                ensure!(
                    !has_leaf && b.id == format!("leaf:{}", building.building),
                    "unmatched leaf"
                );
                has_leaf = true;
                continue;
            }
            ensure!(
                b.footprint.len() >= 2 && b.y[0] <= b.y[1],
                "invalid barrier {}",
                b.id
            );
            if b.kind == "wall" {
                // A degenerate vertical triangle can project to a single
                // point. Use its tiny measured bounds rather than discarding
                // a wall that can still be crossed by a body sweep.
                let mut ring = b.footprint;
                if ring.iter().all(|&p| p == ring[0]) {
                    ring[1][0] += 1e-6
                }
                structure.push(Occluder {
                    id: next,
                    ring,
                    y: b.y,
                });
                next += 1;
                continue;
            }
            ensure!(
                b.kind == "prop" || b.kind == "furniture",
                "unknown obstruction {}",
                b.kind
            );
            let key = b
                .placement
                .as_ref()
                .map_or_else(|| b.id.clone(), |p| format!("{}:{}", b.kind, readable(p)));
            let id = *identities.entry(key).or_insert_with(|| {
                let v = next;
                next += 1;
                v
            });
            let label = b
                .category
                .as_ref()
                .map(readable)
                .unwrap_or_else(|| b.kind.clone());
            labels.entry(id).or_insert(label);
            shapes.entry(id).or_default().push(b.id);
            let [x, z] = area(&b.footprint);
            let y = b.y[0] + (0.77 * (b.y[1] - b.y[0])).min(1.36);
            let kind = if b.kind == "furniture" {
                Kind::Furnishing
            } else {
                Kind::Obstacle
            };
            cues.push(Cue {
                id,
                at: [x, y, z],
                kind,
            });
            // Broader furniture or vehicle ends can emerge before their centre.
            for &[u, v] in &b.footprint {
                if (u - x).hypot(v - z) > 0.77 {
                    cues.push(Cue {
                        id,
                        at: [u * 0.94 + x * 0.06, y, v * 0.94 + z * 0.06],
                        kind,
                    });
                }
            }
            discoverable.push(Occluder {
                id,
                ring: b.footprint,
                y: b.y,
            });
        }
        ensure!(has_leaf, "omitted live leaf");
        let ground = Ground::load(dir)?;
        let input = Inputs {
            scope: registry.scope().clone(),
            revision,
            spaces,
            cues,
            structure,
            discoverable,
            screens: vec![],
            door: gate,
            radius: params.radius,
            standing: params.standing,
            grid,
        };
        let cooked = input.cook(&ground, pins)?;
        let mut survey = cooked.survey;
        let frontage = survey.index_frontage(gate.id, &site.ring, building.address)?;
        let survey = Arc::new(survey);
        Ok(Self {
            survey,
            ground,
            place: building.place,
            frontage,
            address: building.address,
            grid,
            door: gate,
            doorsign: at,
            labels,
            shapes,
            pins: cooked.pins,
            edges: cooked.edges,
            obstructed: cooked.obstructed,
        })
    }

    pub fn destination(
        &self,
        registry: &Registry,
        station: &Station,
        index: usize,
        action: Action,
    ) -> Result<Destination> {
        let landing = self
            .pins
            .get(index)
            .copied()
            .flatten()
            .context("unsupported approach pin")?;
        let p = self.survey.mesh.point(landing);
        ensure!(super::length(p, station.stand) < 1e-5, "different station");
        ensure!(
            self.survey
                .solids
                .clear(p, p, self.survey.radius, self.survey.standing),
            "occupied station"
        );
        let node = registry
            .node(&station.address)
            .context("unidentified target")?;
        let zone = self.survey.zone_at(landing).context("exterior station")?;
        let mut room = station.address.clone();
        room.object = None;
        room.part = None;
        ensure!(
            zone.address == room && zone.source.plan == node.plan,
            "wrong room for object"
        );
        Ok(Destination {
            target: Space {
                address: station.address.clone(),
                source: node.witness(),
            },
            action,
            entrance: self.door.id,
            frontage: self.frontage,
            landing,
            face: station.face,
        })
    }
}
