//! Golden Gate Park preview composition. The landscape meshes belong to
//! eo-landmarks. The player uses the same deck and parapets for collision.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use eo_data::{City, ElevationGrid, LandCover, groundscale};
use eo_landmarks::park::{BRIDGE_WAYS, BridgeSite, PAVEMENT_LIFT_M, PAVING_WAYS, Park, PathSite};
use eo_landmarks::park_canopy::{Crown, PlacedCrown};
use eo_landmarks::set::Structure;
use eo_player::{GroundProvider, SurfaceMesh, TileKey};
use eo_render::camera::{Camera, GAME_FOV_Y_DEG};
use eo_street::StreetWorld;
use glam::{DVec3, Vec3};

const LAKESHORE_PATH: [f64; 2] = [-5053.0, 1124.34]; // sf-city way 1208196258
const RUSTIC_BRIDGE: [f64; 2] = [-5019.0, 1112.35]; // midpoint of way 61154847

pub struct SiteOptions {
    pub water: bool,
    pub ground_cover: bool,
    pub habitat: bool,
    pub margins: bool,
    pub polo_track: bool,
    pub cycle_alignment: bool,
    pub cycle_grade: bool,
    pub cycle_verge: bool,
    pub upper_track: bool,
    pub upper_wear: bool,
    pub verge_life: bool,
    pub turf_fibres: bool,
    pub polo_hedge: bool,
    pub canopy: bool,
    pub conservatory: bool,
    pub flower_detail: bool,
    pub bed_edges: bool,
    pub bank_relief: bool,
    pub bank_flowers: bool,
    pub birds: bool,
    pub trails: bool,
    pub widths: bool,
    pub lake_optics: bool,
}

impl SiteOptions {
    pub(crate) fn from_args(args: &crate::Args, coastal_trees: bool) -> Self {
        Self {
            water: args.look.water,
            ground_cover: args.park_ground_cover && args.park_materials,
            habitat: args.park_habitat,
            margins: args.park_margins && args.park_materials,
            polo_track: args.park_polo_track && args.park_materials,
            cycle_alignment: args.park_cycle_alignment,
            cycle_grade: args.park_cycle_grade,
            cycle_verge: args.park_cycle_verge,
            upper_track: args.park_upper_track,
            upper_wear: args.park_upper_wear,
            verge_life: args.park_verge_life,
            turf_fibres: args.park_turf_fibres,
            polo_hedge: args.park_polo_hedge,
            canopy: args.park_canopy && coastal_trees,
            conservatory: args.park_conservatory,
            flower_detail: args.park_flower_detail,
            bed_edges: args.park_bed_edges && args.park_materials,
            bank_relief: args.park_bank_relief,
            bank_flowers: args.park_bank_flowers,
            birds: args.park_birds,
            trails: args.park_trails,
            widths: args.park_widths,
            lake_optics: args.park_lake_optics && (args.park_materials || args.look.water_profiles || args.look.water_waves),
        }
    }

    pub(crate) fn graded_cycle_track(&self) -> bool {
        self.cycle_grade && self.cycle_verge && self.polo_track && self.margins
    }

    pub(crate) fn lake_shores(&self) -> bool {
        self.water && self.lake_optics
    }

    pub(crate) fn sculpted_banks(&self) -> bool {
        self.bank_relief && self.margins && self.water
    }

    pub(crate) fn worn_track(&self) -> bool {
        self.upper_track && self.margins && self.upper_wear
    }
}

#[derive(Clone, Debug, Default)]
pub struct OutdoorAaaAnchors {
    pub boulders: Vec<eo_landmarks::park_aaa::PlacementAnchor>,
    pub branches: Vec<eo_landmarks::park_aaa::PlacementAnchor>,
    pub benches: Vec<eo_landmarks::park_aaa::PlacementAnchor>,
}

pub struct Preview {
    site: Park,
    pub terrain_patches: eo_render::scene::terrain_detail::ParkPatches,
    pub margins: Option<eo_landmarks::park_margins::Margins>,
    pub upper_track: Option<eo_landmarks::park_upper_track::UpperTrack>,
    pub upper_wear: Option<eo_landmarks::park_upper_track::UpperTrack>,
    cap_water: bool,
    observed_ground: Option<eo_landmarks::park_ground_cover::GroundCoverField>,
    trails: Option<eo_landmarks::park_trails::TrailMask>,
    collision: HashMap<TileKey, SurfaceMesh>,
    excluded_buildings: Vec<&'static str>,
    windmill_camera: eo_landmarks::park_buildings::WindmillCamera,
    conservatory_cameras: Option<eo_landmarks::conservatory::InteriorCameras>,
    pub outdoor_aaa: OutdoorAaaAnchors,
    survey: Option<std::collections::BTreeMap<(i32, i32), Vec<PlacedCrown>>>,
    woodland: HashMap<(i32, i32), Vec<eo_landmarks::ground_cover::ParkTree>>,
    flowers: HashMap<(i32, i32), Vec<eo_landmarks::vegetation::Plant>>,
    waterfowl: Vec<eo_landmarks::vegetation::Plant>,
}

impl Preview {
    /// The Conservatory of Flowers is built in this park (`--park-conservatory`).
    pub fn has_conservatory(&self) -> bool {
        self.conservatory_cameras.is_some()
    }

    /// Sample the highest walkable triangle in `eo-street`'s drawn mesh at `(x, z)`
    /// (captures raised `Layer::Ground` park islands surrounded by mapped paths).
    fn drawn_street_max_y(streets: &StreetWorld, x: f64, z: f64) -> Option<f64> {
        let m = streets.drawn_mesh(eo_street::tile_key(x, z));
        let mut best = f64::NEG_INFINITY;
        for (tri, layer) in m.indices.chunks_exact(3).zip(m.layers.iter()) {
            if !layer.walkable() {
                continue;
            }
            let p = [0, 1, 2].map(|k| m.positions[tri[k] as usize].map(f64::from));
            let (ax, az) = (p[0][0], p[0][2]);
            let (bx, bz) = (p[1][0], p[1][2]);
            let (cx, cz) = (p[2][0], p[2][2]);
            if x < ax.min(bx).min(cx) || x > ax.max(bx).max(cx)
                || z < az.min(bz).min(cz) || z > az.max(bz).max(cz)
            {
                continue;
            }
            let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
            if det.abs() < 1e-10 {
                continue;
            }
            let w0 = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
            let w1 = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                best = best.max(w0 * p[0][1] + w1 * p[1][1] + w2 * p[2][1]);
            }
        }
        best.is_finite().then_some(best)
    }

    pub fn build(
        root: &Path,
        city: &City,
        elevation: &ElevationGrid,
        land: Option<&LandCover>,
        streets: Option<&StreetWorld>,
        options: SiteOptions,
    ) -> Result<(Self, Vec<Structure>)> {
        let bridges = match streets {
            Some(streets) => BRIDGE_WAYS
                .into_iter()
                .map(|(id, name)| {
                    let way = streets
                        .city
                        .segments
                        .iter()
                        .find(|s| s.street_id.as_deref() == Some(id))
                        .with_context(|| {
                            format!("park footbridge {id} missing from the street plan")
                        })?;
                    let a = *way
                        .points
                        .first()
                        .context("park footbridge has no starting point")?;
                    let b = *way
                        .points
                        .last()
                        .context("park footbridge has no ending point")?;
                    ensure!(a != b && way.width > 0.0, "invalid park footbridge {id}");
                    Ok(BridgeSite {
                        name,
                        ends: [a, b],
                        clear_width: way.width,
                    })
                })
                .collect::<Result<_>>()?,
            None => Vec::new(),
        };
        let mut paths = match streets {
            Some(streets) => PAVING_WAYS
                .into_iter()
                .chain(
                    ["867911034", "906618460", "1168981589", "25176492"]
                        .into_iter()
                        .filter(|id| {
                            (options.conservatory || options.trails)
                                && !(options.conservatory
                                    && matches!(*id, "867911034" | "1168981589"))
                        }),
                )
                .chain(
                    ["25176503", "444116279"]
                        .into_iter()
                        .filter(|_| options.conservatory && !options.trails),
                )
                .map(|id| {
                    let street_id = format!("sf-street-{id}");
                    let width = streets
                        .city
                        .segments
                        .iter()
                        .find(|s| s.street_id.as_deref() == Some(&street_id))
                        .with_context(|| format!("park path {id} missing from the street plan"))?
                        .width;
                    let road = city
                        .roads
                        .iter()
                        .find(|r| r.id == id)
                        .with_context(|| format!("park path {id} missing from the city map"))?;
                    Ok(PathSite {
                        polo_track: options.polo_track && matches!(id, "476283407" | "476283408"),
                        points: road.points64.clone(),
                        width,
                    })
                })
                .collect::<Result<_>>()?,
            None => Vec::new(),
        };
        if streets.is_some() && options.polo_track && options.cycle_alignment {
            PathSite::restore_cycle_oval(root, &mut paths)?;
        }
        let mut site = Park::load(root, elevation, bridges, paths)?;
        if options.graded_cycle_track() && let Some(w) = streets
        {
            site.cycle_grade = Some(eo_landmarks::park_relief::ParkRelief::load_cycle_grade(root, w.o.open_ground_lift)?);
        }
        if options.lake_shores() {
            site.load_littoral(root)?;
        }
        let ground = |x, z| {
            streets.map_or_else(
                || elevation.ground(x, z),
                |w| w.surface_at(x, z, None).max(w.carpet_y(x, z)),
            )
        };
        let blocked = |x, z| {
            streets.is_some_and(|w| w.buildings.contains(x, z) || w.paved_at(x, z).is_some())
        };
        let m = &elevation.meta;
        let grid = eo_render::scene::terrain_detail::Lattice {
            ox: m.origin_x,
            oz: m.origin_z,
            cell: m.cell_size,
            width: m.width as i64,
            height: m.height as i64,
        };
        let mut margins = options.margins.then(|| site.bank_margins_with_track(options.cycle_verge));
        let mut verge_only_margins = (options.verge_life && margins.is_none())
            .then(|| site.bank_margins_with_track(options.polo_track));
        // Trail rasterization writes a separate channel after placing the walkable mesh.
        let banks = margins.as_ref().map(|m| m.clone());
        let cap = |x, z, y| {
            let capped = site.ground_under_water(x, z, y);
            match &banks {
                Some(m) if options.water => {
                    m.bank_ground(x, z, capped, || site.lake_level_at(x, z).is_some())
                }
                _ => capped,
            }
        };
        let shore_bed = |x, z| {
            grid.detail_height_at(x, z, &|x, z| {
                cap(x, z, site.surveyed_ground(x, z, ground(x, z)))
            })
        };
        let bounds = site.relief.bounds();
        let refine_banks = options.sculpted_banks();
        let terrain_patches = eo_render::scene::terrain_detail::ParkPatches::new(
            grid, bounds, site.bank_bounds().filter(|_| refine_banks)
                .chain(site.cycle_grade.iter().map(|grade| grade.bounds())),
        );
        let terrain = |x, z| {
            let base = streets.map_or_else(
                || elevation.ground(x, z),
                |w| f64::from(w.carpet_vertex(x as f32, z as f32)),
            );
            cap(x, z, site.surveyed_ground(x, z, base))
        };
        let drawn_ground = |x, z| {
            if terrain_patches.has_banks {
                return terrain_patches.ground(x, z, &terrain);
            }
            let fine = x >= bounds[0] && x <= bounds[2] && z >= bounds[1] && z <= bounds[3];
            if fine {
                grid.detail_height_at(x, z, &terrain)
            } else {
                grid.base_height_at(x, z, &terrain)
            }
        };
        let observed_ground = options
            .ground_cover
            .then(|| eo_landmarks::park_ground_cover::GroundCoverField::load(root))
            .transpose()?;
        let trails = if options.trails {
            Some(eo_landmarks::park_trails::load_with_margins(
                root,
                &drawn_ground,
                options.widths,
                observed_ground.as_ref(),
                margins.as_mut().or(verge_only_margins.as_mut()),
            )?)
        } else {
            None
        };
        let upper_track = (options.upper_track && options.margins)
            .then(|| eo_landmarks::park_upper_track::UpperTrack::load(root))
            .transpose()?;
        let upper_wear = options.worn_track()
            .then(|| eo_landmarks::park_upper_track::UpperTrack::load_worn_surface(root))
            .transpose()?;
        if let (Some(surface), Some(map)) = (upper_wear.as_ref().or(upper_track.as_ref()), &mut margins) {
            surface.write_to(map)?;
        }
        let circulation = |x, z| blocked(x, z) || trails.as_ref().is_some_and(|t| t.mask.contains(x, z));
        let blocked = |x, z| circulation(x,z)
            || upper_track.as_ref().is_some_and(|t| t.contains(x, z))
            || upper_wear.as_ref().is_some_and(|t| t.contains(x, z));
        let mut habitat = options
            .habitat
            .then(|| eo_landmarks::park_habitat::Habitat::load(root))
            .transpose()?;
        let survey = if options.canopy {
            let mut tiles = std::collections::BTreeMap::<_, Vec<_>>::new();
            let crowns = match habitat.as_mut() {
                Some(h) => std::mem::take(&mut h.crowns),
                None => Crown::load(root)?,
            };
            for mut crown in crowns {
                if habitat.is_some() {
                    let Some(root) = crown.dry_root(|x, z| {
                        site.contains(x, z)
                            && !blocked(x, z)
                            && !site.blocks_planting(x, z)
                            && site.lake_level_at(x, z).is_none()
                    }) else {
                        continue;
                    };
                    [crown.x, crown.z] = root;
                }
                let (x, z) = (crown.x, crown.z);
                if blocked(x, z) || site.blocks_planting(x, z) || !site.contains(x, z) {
                    continue;
                }
                let forked = habitat.is_some() && crown.habitat_form();
                let mut placed = crown.place(drawn_ground(x, z));
                placed.forked = forked;
                if options.margins && placed.palm_scale.is_none() {
                    let yaw = placed.stem.yaw;
                    let offset = [
                        yaw.cos() * f64::from(crown.major),
                        -yaw.sin() * f64::from(crown.major),
                    ];
                    let cover = |sign: f64| {
                        observed_ground
                            .as_ref()
                            .and_then(|field| {
                                field.sample(x + sign * offset[0], z + sign * offset[1])
                            })
                            .map_or(0.0, |g| g.canopy)
                    };
                    let individual =
                        eo_landmarks::vegetation::hash(x.floor() as i64, z.floor() as i64, 904)
                            as f32
                            - 0.5;
                    placed.lean = Some(
                        (0.47 * (cover(-1.0) - cover(1.0)) + 0.59 * individual).clamp(-0.51, 0.51),
                    );
                }
                tiles
                    .entry(eo_street::tile_key(x, z))
                    .or_default()
                    .push(placed);
            }
            eprintln!(
                "park canopy: {} placed crowns",
                tiles.values().map(Vec::len).sum::<usize>()
            );
            // (`--canopy-shade`, plan LI5.4) the measured crowns into the occlusion pass's
            // crowns' map (props canopy_feed.rs): the sky they hide from the ground under them
            if eo_look::light_truth::light_truth().canopy_shade {
                let placed: Vec<PlacedCrown> = tiles.values().flatten().copied().collect();
                crate::props::canopy_feed::record_park(&placed);
            }
            Some(tiles)
        } else {
            None
        };
        let cycle_verge = options.cycle_verge && options.polo_track && options.margins;
        let (mut structures, mut bridge, trees) = site.build_with_track_ground(
            land,
            &ground,
            &blocked,
            options.water,
            &shore_bed,
            !options.canopy,
            cycle_verge.then_some(&drawn_ground),
        );
        let windmill_ground = |x, z| {
            let base = ground(x, z).max(drawn_ground(x, z));
            streets
                .and_then(|w| Self::drawn_street_max_y(w, x, z))
                .map_or(base, |y| base.max(y))
        };
        structures.extend(eo_landmarks::park_buildings::build_exteriors_with_grounds(
            city,
            &ground,
            &windmill_ground,
            options.conservatory,
        )?);
        let mut excluded_buildings = Vec::new();
        for wm in eo_landmarks::park_buildings::windmill_interiors(city, &windmill_ground)? {
            excluded_buildings.push(wm.record_id);
            bridge.deck.extend(wm.walk);
            bridge.parapets.extend(wm.barrier);
        }
        let windmill_camera =
            eo_landmarks::park_buildings::dutch_windmill_camera(city, &windmill_ground)?;
        let mut flowers: HashMap<_, Vec<_>> = HashMap::new();
        if options.verge_life {
            use eo_landmarks::park_verge_life::{self, FORMS};
            // Keep the shader's optional inputs independent of the placement masks.
            let local_cover;
            let map = margins.as_ref().or(verge_only_margins.as_ref()).expect("park verge margins");
            let cover = match &observed_ground {
                Some(c) => c,
                None => {
                    local_cover = eo_landmarks::park_ground_cover::GroundCoverField::load(root)?;
                    &local_cover
                }
            };
            let counts = park_verge_life::place(map, cover, &drawn_ground, &|x, z| {
                site.contains(x,z) && !blocked(x,z) && !site.blocks_planting(x,z)
                    && site.lake_level_at(x,z).is_none()
            }, |p| {
                flowers.entry(eo_street::tile_key(p.pos[0],p.pos[2])).or_default().push(p);
            });
            for (form, count) in FORMS.iter().zip(counts) {
                eprintln!("park verge: {count} {}", form.name());
            }
        }
        if options.polo_hedge {
            let hedge = eo_landmarks::polo_hedge::load(root)?;
            let (shoots, wood) = hedge.place(&drawn_ground, &|x,z|
                blocked(x,z) || site.blocks_planting(x,z) || !site.contains(x,z));
            eprintln!("Polo Fields hedge: {} supported foliage instances and {} woody mesh batches", shoots.len(), wood.len());
            structures.extend(wood);
            for plant in shoots {
                flowers.entry(eo_street::tile_key(plant.pos[0],plant.pos[2])).or_default().push(plant);
            }
        }
        if let (Some(surface), Some(mapped)) = (&upper_wear, &upper_track) {
            let mut count = 0;
            let mut plant = |plant: eo_landmarks::vegetation::Plant| {
                count += 1;
                flowers.entry(eo_street::tile_key(plant.pos[0],plant.pos[2])).or_default().push(plant);
            };
            if options.turf_fibres {
                surface.worn_tillers(mapped,&drawn_ground,&circulation,&mut plant);
                eprintln!("upper running track: {count} worn grass clusters at the mineral edge");
            } else {
                surface.turf_remnants(mapped,&drawn_ground,&blocked,&mut plant);
                eprintln!("upper running track: {count} rooted patches of short turf in the worn verge");
            }
        }
        if cycle_verge {
            site.cycle_edge_blades(&drawn_ground, options.turf_fibres, |plant| {
                flowers.entry(eo_street::tile_key(plant.pos[0], plant.pos[2])).or_default().push(plant);
            });
        }
        if options.bank_flowers && options.water {
            let shore = site.north_bank_plants(&drawn_ground,&blocked);
            let flowers_count = shore.iter().filter(|p| matches!(p.kind, eo_landmarks::vegetation::Kind::SeepMonkeyflower(_))).count();
            eprintln!("North Lake: {flowers_count} seep monkeyflower colonies and {} native rush stands",shore.len()-flowers_count);
            for plant in shore {
                flowers.entry(eo_street::tile_key(plant.pos[0], plant.pos[2])).or_default().push(plant);
            }
        }
        let mut waterfowl = Vec::new();
        if options.birds && options.water {
            for bird in site.waterfowl() {
                waterfowl.push(bird);
                flowers.entry(eo_street::tile_key(bird.pos[0],bird.pos[2])).or_default().push(bird);
            }
        }
        if let Some(m) = &margins
            && options.ground_cover
        {
            use eo_landmarks::vegetation::{BankForm, Kind, Plant, TIP_NONE, hash};
            let mut counts = [0usize; 2];
            let headpond = site.headpond_bounds();
            for (i, pixel) in m.rgba.chunks_exact(4).enumerate() {
                if pixel[1..4] == [255, 0, 255] {
                    continue; // Mown cycle-track turf has its own short blades.
                }
                let bank = options.water && pixel[1] < 68;
                if !bank && !(133..=173).contains(&pixel[0]) {
                    continue;
                }
                let (u, v) = ((i % m.width as usize) as i64, (i / m.width as usize) as i64);
                let clump = hash(u / 5, v / 5, 1784);
                if clump < 0.28 || hash(u, v, 1973) > (if bank { 0.53 } else { 0.37 }) * clump {
                    continue;
                }
                let x = m.origin[0] + (u as f64 + 0.16 + 0.68 * hash(u, v, 678)) * m.cell;
                let z = m.origin[1] + (v as f64 + 0.16 + 0.68 * hash(u, v, 943)) * m.cell;
                if blocked(x, z) || site.blocks_planting(x, z) || !site.contains(x, z) {
                    continue;
                }
                let y = drawn_ground(x, z);
                let water = site.lake_level_at(x, z);
                if water.is_some_and(|level| !bank || level - y > 0.44) {
                    continue;
                }
                let managed = headpond.is_some_and(|b| {
                    x >= b.min_x - 3.0
                        && x <= b.max_x + 3.0
                        && z >= b.min_z - 3.0
                        && z <= b.max_z + 3.0
                });
                if managed && water.is_some() {
                    continue;
                }
                let rush = bank
                    && !managed
                    && clump > 0.52
                    && f64::from(u16::from_le_bytes([pixel[2], pixel[3]])) * 0.01 - 128.0
                        > y - 0.48;
                let size = (0.56 + 0.78 * hash(u, v, 632)) as f32;
                let tone = (0.74 + 0.22 * hash(u, v, 267)) as f32;
                let grad = [
                    (drawn_ground(x + 0.35, z) - drawn_ground(x - 0.35, z)) / 0.70,
                    (drawn_ground(x, z + 0.35) - drawn_ground(x, z - 0.35)) / 0.70,
                ]
                .map(|a| a.clamp(-1.4, 1.4) as f32);
                let plant = Plant {
                    kind: if rush {
                        Kind::Bank(BankForm::Rush)
                    } else {
                        Kind::Tuft
                    },
                    pos: [x, y, z],
                    yaw: hash(u, v, 145) * std::f64::consts::TAU,
                    scale: if rush {
                        [size * 0.65, size * 0.72, size * 0.65]
                    } else {
                        [size * 1.2, size * 1.41, size * 1.2]
                    },
                    rank: hash(u, v, 954) as f32,
                    tint: [tone * 0.94, tone, tone * 0.77],
                    grad,
                    tip: TIP_NONE,
                };
                flowers
                    .entry(eo_street::tile_key(x, z))
                    .or_default()
                    .push(plant);
                counts[rush as usize] += 1;
            }
            eprintln!(
                "park margins: {} tuft clumps, {} rush clumps",
                counts[0], counts[1]
            );
        }
        if let Some(habitat) = habitat {
            let mut counts = [0u32; 5];
            for site_plant in habitat.plants {
                let (x, z) = site_plant.position();
                if blocked(x, z) || site.blocks_planting(x, z) || !site.contains(x, z) {
                    continue;
                }
                let ground = drawn_ground(x, z);
                if let Some(level) = site.lake_level_at(x, z)
                    && (!options.water || !site_plant.emergent() || level - ground > 0.85)
                {
                    continue;
                }
                counts[site_plant.form as usize] += 1;
                flowers
                    .entry(eo_street::tile_key(x, z))
                    .or_default()
                    .push(site_plant.plant(ground));
            }
            eprintln!(
                "park habitat: {} cattail, {} thicket, {} fern, {} evergreen scrub, {} rush stands",
                counts[0], counts[1], counts[2], counts[3], counts[4]
            );
        }
        let mut conservatory_cameras = None;
        if options.conservatory {
            let bed_ground = |x, z| {
                grid.base_height_at(x, z, &|x, z| {
                    streets.map_or_else(
                        || elevation.ground(x, z),
                        |w| f64::from(w.carpet_vertex(x as f32, z as f32)),
                    )
                })
            };
            let garden = eo_landmarks::conservatory_garden::build(root, &bed_ground, eo_landmarks::conservatory_garden::Bedding { detail: options.flower_detail, birds: options.birds, turf_ground: options.bed_edges.then_some(&drawn_ground) })?;
            structures.extend(garden.surfaces);
            bridge.deck.extend(garden.walkable);
            bridge.parapets.extend(garden.rails);
            for plant in garden.flowers {
                flowers
                    .entry(eo_street::tile_key(plant.pos[0], plant.pos[2]))
                    .or_default()
                    .push(plant);
            }
            let conservatory_ring: Vec<[f64; 2]> = city
                .buildings
                .iter()
                .find(|b| {
                    b.id.trim_start_matches("sf-building-")
                        == eo_landmarks::conservatory::RECORD_ID
                })
                .context("Conservatory of Flowers building footprint missing from city")?
                .ring
                .iter()
                .map(|p| p.map(f64::from))
                .collect();
            let interior = eo_landmarks::conservatory::interior_collision(&conservatory_ring, &ground);
            excluded_buildings.push(eo_landmarks::conservatory::RECORD_ID);
            bridge.deck.extend(interior.walk);
            bridge.parapets.extend(interior.barrier);
            conservatory_cameras = Some(eo_landmarks::conservatory::interior_cameras(
                &conservatory_ring,
                &ground,
            ));
        }
        let mut woodland: HashMap<_, Vec<_>> = HashMap::new();
        for tree in trees {
            woodland
                .entry(eo_street::tile_key(tree.x, tree.z))
                .or_default()
                .push(tree);
        }
        // Curated outdoor Golden Gate Park anchors for opt-in `--park-aaa-assets` (mossy shoreline
        // boulders, fallen woodland branches, rustic garden benches), each verified dry and clear
        // of mapped walkways, trails, roads, and buildings.
        let mut outdoor_aaa = OutdoorAaaAnchors::default();
        let clear_outdoor = |x: f64, z: f64, pad: f64| -> bool {
            site.contains(x, z)
                && site.lake_level_at(x, z).is_none()
                && !blocked(x, z)
                && !blocked(x + pad, z)
                && !blocked(x - pad, z)
                && !blocked(x, z + pad)
                && !blocked(x, z - pad)
        };
        let boulder_specs: [([f64; 2], f64, f64, u32); 10] = [
            // North Lake east bank & wooded rocky margin
            ([-7259.2, 922.4], 0.45, 0.72, 0),
            ([-7260.4, 926.1], 1.85, 0.85, 1),
            ([-7258.0, 917.2], 2.90, 0.78, 2),
            ([-7267.8, 928.5], 0.95, 0.92, 3),
            ([-7269.2, 922.8], 4.10, 0.80, 4),
            // Blue Heron Lake / Rustic Bridge / Strawberry Hill wooded rocky shore
            ([-5044.5, 1118.2], 1.15, 0.88, 5),
            ([-5035.0, 1114.6], 2.40, 0.76, 6),
            ([-5027.4, 1116.8], 3.70, 0.84, 0),
            ([-5011.2, 1108.5], 5.10, 0.90, 2),
            ([-5008.6, 1115.2], 0.60, 0.74, 4),
        ];
        for (raw_xz, yaw, sc, variant) in boulder_specs {
            let [x, z] = groundscale::plan(raw_xz);
            if clear_outdoor(x, z, 0.85) {
                let y = drawn_ground(x, z) - 0.08;
                outdoor_aaa.boulders.push(eo_landmarks::park_aaa::PlacementAnchor {
                    pos: [x, y, z],
                    yaw,
                    scale: [sc, sc, sc],
                    variant,
                });
            }
        }
        let branch_specs: [([f64; 2], f64, f64, u32); 5] = [
            ([-7259.6, 920.8], 0.82, 0.95, 0),
            ([-7261.0, 924.8], 2.15, 1.05, 1),
            ([-7257.5, 923.5], 4.25, 0.90, 2),
            ([-5038.5, 1116.4], 3.10, 0.92, 1),
            ([-5024.0, 1119.2], 5.05, 1.08, 2),
        ];
        for (raw_xz, yaw, sc, variant) in branch_specs {
            let [x, z] = groundscale::plan(raw_xz);
            if clear_outdoor(x, z, 0.65) {
                let y = drawn_ground(x, z) - 0.03;
                outdoor_aaa.branches.push(eo_landmarks::park_aaa::PlacementAnchor {
                    pos: [x, y, z],
                    yaw,
                    scale: [sc, sc, sc],
                    variant,
                });
            }
        }
        // Golden Gate Park already renders 154 surveyed mapped timber benches cleanly along
        // its paths; omit ad-hoc outdoor `rustic_garden_bench` placements so no unmapped
        // bench collides with Conservatory Valley flowerbeds or shoreline willow thickets.
        let trail_mask = trails.map(|paths| {
            structures.extend(paths.surfaces);
            bridge.deck.extend(paths.walkable);
            paths.mask
        });
        let mut collision: HashMap<TileKey, SurfaceMesh> = HashMap::new();
        for (deck, triangles) in [(true, bridge.deck), (false, bridge.parapets)] {
            for tri in triangles {
                let [low_x, high_x, low_z, high_z] = [
                    tri.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
                    tri.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max),
                    tri.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min),
                    tri.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max),
                ];
                let low = TileKey::of(low_x, low_z);
                let high = TileKey::of(high_x, high_z);
                for x in low.x..=high.x {
                    for z in low.z..=high.z {
                        let tile = collision.entry(TileKey { x, z }).or_default();
                        if deck {
                            tile.street.push(tri);
                        } else {
                            tile.barrier.push(tri);
                        }
                    }
                }
            }
        }
        Ok((
            Self {
                site,
                upper_track,
                upper_wear,
                cap_water: options.water,
                terrain_patches,
                margins,
                observed_ground,
                trails: trail_mask,
                collision,
                excluded_buildings,
                windmill_camera,
                conservatory_cameras,
                outdoor_aaa,
                woodland,
                flowers,
                waterfowl,
                survey,
            },
            structures,
        ))
    }

    pub(crate) fn flower_tiles(&self) -> impl Iterator<Item = ((i32, i32), &[eo_landmarks::vegetation::Plant])> {
        self.flowers.iter().map(|(&key, rows)| (key, rows.as_slice()))
    }

    pub fn flower_tile(&self, key: (i32, i32)) -> &[eo_landmarks::vegetation::Plant] {
        self.flowers.get(&key).map_or(&[], Vec::as_slice)
    }

    /// Exclude walkable park landmark footprints (Conservatory of Flowers when
    /// `--park-conservatory` is active, plus Dutch & Murphy Windmills) from the
    /// solid extruded `BuildingSet` collision prisms so the player enters their
    /// authored walkable interiors cleanly.
    pub fn exclude_walkable_buildings(
        &self,
        city: &City,
        buildings: &mut eo_player::BuildingSet,
    ) {
        if self.excluded_buildings.is_empty() {
            return;
        }
        let mut excluded = Vec::new();
        for (index, b) in city.buildings.iter().enumerate() {
            let id = b.id.trim_start_matches("sf-building-");
            if self.excluded_buildings.contains(&id) {
                excluded.push(index as u32);
            }
        }
        if !excluded.is_empty() {
            for ids in buildings.by_tile.values_mut() {
                ids.retain(|id| !excluded.contains(id));
            }
        }
    }

    pub fn has_survey(&self) -> bool {
        self.survey.is_some()
    }

    pub fn survey_trees(&self) -> impl Iterator<Item = &PlacedCrown> {
        self.survey
            .iter()
            .flat_map(|tiles| tiles.values().flatten())
    }

    pub fn survey_tile(&self, key: (i32, i32)) -> &[PlacedCrown] {
        self.survey
            .as_ref()
            .and_then(|tiles| tiles.get(&key))
            .map_or(&[], Vec::as_slice)
    }

    pub fn woodland(&self, key: (i32, i32)) -> &[eo_landmarks::ground_cover::ParkTree] {
        self.woodland.get(&key).map_or(&[], Vec::as_slice)
    }

    pub fn ground_sample(
        &self,
        x: f64,
        z: f64,
    ) -> Option<eo_landmarks::park_ground_cover::GroundSample> {
        self.observed_ground.as_ref()?.sample(x, z)
    }

    pub fn is_grove(
        &self,
        cover: &eo_landmarks::ground_cover::GroundCover,
        x: f64,
        z: f64,
    ) -> bool {
        self.contains(x, z) && matches!(cover.tree_class_at(x, z), 1 | 2)
    }

    /// Stand only on the actual clipped tread. The planting mask alone can extend
    /// beyond the mesh at a verge or span a cut in the path.
    pub(crate) fn trail_y(&self, x: f64, z: f64) -> Option<f64> {
        if !self.trails.as_ref()?.contains(x, z) {
            return None;
        }
        let mesh = self.collision.get(&TileKey::of(x, z))?;
        mesh.street.iter().filter_map(|tri| {
            let [a, b, c] = tri.map(|p| glam::DVec2::new(p[0] - x, p[2] - z));
            let w = [b.perp_dot(c), c.perp_dot(a), a.perp_dot(b)];
            let sum = w.iter().sum::<f64>();
            if sum.abs() < 1e-10 || w.iter().any(|&v| v * sum < 0.0) {
                return None;
            }
            Some((w[0] * tri[0][1] + w[1] * tri[1][1] + w[2] * tri[2][1]) / sum)
        }).max_by(f64::total_cmp)
    }

    pub fn has_trails(&self) -> bool {
        self.trails.is_some()
    }

    pub fn blocks_planting(&self, x: f64, z: f64) -> bool {
        self.site.blocks_planting(x, z) || self.trails.as_ref().is_some_and(|t| t.contains(x, z))
            || self.upper_track.as_ref().is_some_and(|t| t.contains(x, z))
            || self.upper_wear.as_ref().is_some_and(|t| t.contains(x, z))
    }

    pub fn all_trees(&self) -> impl Iterator<Item = eo_landmarks::ground_cover::ParkTree> + '_ {
        self.woodland.values().flatten().copied()
    }

    pub fn contains(&self, x: f64, z: f64) -> bool {
        self.site.contains(x, z)
    }

    pub fn ground_y(&self, x: f64, z: f64, y: f64) -> f64 {
        let y = self.site.surveyed_ground(x, z, y);
        if self.cap_water {
            let y = self.site.ground_under_water(x, z, y);
            self.margins.as_ref().map_or(y, |m| {
                m.bank_ground(x, z, y, || self.site.lake_level_at(x, z).is_some())
            })
        } else {
            y
        }
    }

    /// Signed bank distance for Golden Gate Park's 29 lakes (`LiquidBedSource` wall reflection).
    pub fn lake_bank_sdf_at(&self, x: f64, z: f64, max_dist_m: f64) -> Option<(f32, f32)> {
        self.site.lake_bank_sdf_at(x, z, max_dist_m)
    }

    /// Append live liquid impulses for swimming GGP mallards (exact analytical match to
    /// `props_types.wgsl::pr_swim_phase` & `props_instance.wgsl::pr_world`) within the liquid window.
    pub fn append_waterfowl_impulses(
        &self,
        eye: Vec3,
        props_time_s: f64,
        out: &mut Vec<eo_render::liquid::LiquidImpulse>,
        max_out: usize,
    ) {
        if self.waterfowl.is_empty() || out.len() >= max_out {
            return;
        }
        let max_r2 = 96.0_f32 * 96.0;
        for bird in &self.waterfowl {
            if out.len() >= max_out {
                break;
            }
            let bx = bird.pos[0] as f32;
            let by = bird.pos[1] as f32;
            let bz = bird.pos[2] as f32;
            let dx_cam = bx - eye.x;
            let dz_cam = bz - eye.z;
            if dx_cam * dx_cam + dz_cam * dz_cam > max_r2 {
                continue;
            }
            let yaw = bird.yaw as f32;
            let variant_byte = ((bird.rank * 255.0) as u32) & 255;
            let seed = variant_byte as f32 * 0.027 + yaw;
            let omega = 0.27 + 0.025 * seed.sin();
            let u = props_time_s as f32 * omega + seed;
            let phase = u + 0.18 * (u * 2.0).sin() + 0.025 * (u * 8.0).sin();
            let dphase_dt = omega * (1.0 + 0.36 * (u * 2.0).cos() + 0.20 * (u * 8.0).cos());
            let (sp, cp) = phase.sin_cos();
            let lx = 0.84 * cp;
            let lz = 1.16 * sp;
            let lv_x = -0.84 * sp * dphase_dt;
            let lv_z = 1.16 * cp * dphase_dt;
            let (sy, cy) = yaw.sin_cos();
            let wx = bx + (lx * cy + lz * sy);
            let wz = bz + (-lx * sy + lz * cy);
            let wvx = lv_x * cy + lv_z * sy;
            let wvz = -lv_x * sy + lv_z * cy;
            let paddle = 0.14 + 0.12 * (0.5 + 0.5 * (phase * 4.0).sin());
            out.push(eo_render::liquid::LiquidImpulse::new(
                [wx, by, wz],
                0.36,
                [wvx, -paddle, wvz],
                1.15,
            ));
        }
    }

    /// Whether `(x, z)` lies on a Golden Gate Park lake, sculpted shoreline bank,
    /// or historic footbridge abutment where `ParkPatches` (2 m bank relief) owns
    /// the ground and `eo-street`'s uncarved `ground_overlay` must stand down.
    pub fn suppresses_street_ground(&self, x: f64, z: f64) -> bool {
        if !self.contains(x, z) {
            return false;
        }
        self.site.lake_level_at(x, z).is_some()
            || self.margins.as_ref().is_some_and(|m| m.near_bank(x, z))
            || self.site.near_bridge(x, z, 6.0)
            || (self.cap_water && self.site.near_lake(x, z, 5.0))
    }

    /// Terrain's normal.w is free on ordinary inland 8 m vertices. Preserve the
    /// separate coastal and survey encodings (colour alpha below 255).
    pub fn tag_terrain(
        &self,
        scene: &mut eo_render::scene::Scene,
        cover: &eo_landmarks::ground_cover::GroundCover,
        land: Option<&LandCover>,
    ) {
        let bounds = self.site.bounds();
        for o in &scene.objects {
            if o.kind != eo_render::scene::ObjectKind::Terrain as u32 {
                continue;
            }
            if f64::from(o.max[0]) < bounds.min_x
                || f64::from(o.min[0]) > bounds.max_x
                || f64::from(o.max[2]) < bounds.min_z
                || f64::from(o.min[2]) > bounds.max_z
            {
                continue;
            }
            let indices =
                &scene.indices[o.first_index as usize..(o.first_index + o.index_count) as usize];
            let Some(&last) = indices.iter().max() else {
                continue;
            };
            let start = o.base_vertex as usize;
            for v in &mut scene.vertices[start..=start + last as usize] {
                let [x, _, z] = v.pos.map(f64::from);
                if v.color >> 24 != 255 || !self.contains(x, z) {
                    continue;
                }
                let class = land.map_or(0, |l| l.class_at(x, z));
                let code = match cover.tone_name_at(x, z) {
                    Some("understory") => 127,
                    Some("grass") if class == 10 && cover.tree_class_at(x, z) == 2 => 122,
                    Some("dryGrass" | "wildGrass" | "duneScrub") => 73,
                    Some("grass") => 32,
                    _ => continue,
                };
                if let Some(sample) = self.ground_sample(x, z) {
                    // Canopy is measured from above. The surface beneath it comes from
                    // the mapped land use: a tree can stand over a maintained lawn.
                    let mapped_wood = matches!(code, 122 | 127);
                    let canopy = sample.canopy;
                    let forest = if mapped_wood {
                        0.42 + 0.54 * canopy
                    } else {
                        canopy * if code == 73 { 0.52 } else { 0.24 }
                    };
                    if let Some(green) = sample.green {
                        // Keep the site's existing colour and local variation. Only
                        // open pixels with lower vegetation response shift toward straw.
                        let bytes = v.color.to_le_bytes();
                        let base =
                            eo_data::roof_colours::rgb8_linear([bytes[0], bytes[1], bytes[2]]);
                        let dry = (1.0 - green).powi(2) * if code == 73 { 0.54 } else { 0.26 };
                        let straw = eo_data::roof_colours::rgb8_linear([146, 127, 79]);
                        let rgb: [f32; 3] =
                            std::array::from_fn(|k| base[k] + dry * (straw[k] - base[k]));
                        v.color = eo_render::landmarks::pack_colour(&rgb);
                    }
                    // Negative values are reserved here for this site's ordinary
                    // inland vertices; the coastal terrain keeps its alpha tag.
                    let value = -(1_i32 + (forest * 126.0).round() as i32);
                    v.normal = (v.normal & 0x00ff_ffff) | (u32::from(value as i8 as u8) << 24);
                } else {
                    v.normal = (v.normal & 0x00ff_ffff) | (code << 24);
                }
            }
        }
    }
}

pub struct ParkGround {
    pub base: Arc<dyn GroundProvider>,
    pub park: Arc<Preview>,
}

impl GroundProvider for ParkGround {
    fn ground_y(&self, x: f64, z: f64) -> f64 {
        if self.park.terrain_patches.has_banks && self.park.terrain_patches.weight(x, z) > 0.0
            && let Some(y) = eo_data::detail_ground::height(x, z)
        {
            return y;
        }
        self.park.ground_y(x, z, self.base.ground_y(x, z))
    }

    fn water_column(&self, x: f64, z: f64) -> Option<(f64, f64)> {
        if let Some(col) = self.base.water_column(x, z) {
            return Some(col);
        }
        if self.park.cap_water
            && let Some(level) = self.park.site.lake_level_at(x, z)
        {
            let floor = self.ground_y(x, z);
            if floor < level {
                return Some((floor, level));
            }
        }
        None
    }

    fn multi_level(&self) -> bool {
        self.base.multi_level()
    }

    fn terrain_cut(&self, x: f64, z: f64) -> Option<f64> {
        self.base.terrain_cut(x, z)
    }

    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        let base = self.base.surface_tile(key);
        let Some(bridge) = self.park.collision.get(&key) else {
            return base;
        };
        let mut surface = base.unwrap_or_default();
        surface.street.extend_from_slice(&bridge.street);
        surface.barrier.extend_from_slice(&bridge.barrier);
        Some(surface)
    }
}

pub fn lakeshore(world: &crate::World) -> (DVec3, f64) {
    let [x, z] = groundscale::plan(LAKESHORE_PATH);
    let [tx, tz] = groundscale::plan(RUSTIC_BRIDGE);
    let y = path_elevation(world, x, z);
    // Player yaw zero looks south. The renderer uses zero for north.
    (DVec3::new(x, y, z), (tx - x).atan2(tz - z))
}

fn path_elevation(world: &crate::World, x: f64, z: f64) -> f64 {
    let coarse = world.street.as_ref().map_or_else(
        || world.elevation.ground(x, z),
        |s| s.world.surface_at(x, z, None),
    );
    world
        .park
        .as_ref()
        .map_or(coarse, |site| site.ground_y(x, z, coarse))
        + PAVEMENT_LIFT_M
}

/// Mapped western footway of the display beds, looking toward the Conservatory entrance.
pub fn conservatory_camera(world: &crate::World, aspect: f32, far: f32) -> Camera {
    let [x, z] = groundscale::plan([-3589.0, 666.6]);
    let [tx, tz] = groundscale::plan([-3592.1, 600.0]);
    let y = path_elevation(world, x, z) + f64::from(crate::bench::EYE_HEIGHT_M);
    let target = Vec3::new(
        tx as f32,
        (world.elevation.ground(tx, tz) + 6.5) as f32,
        tz as f32,
    );
    crate::bench::look_at(
        Vec3::new(x as f32, y as f32, z as f32),
        target,
        far,
        aspect,
        GAME_FOV_Y_DEG,
    )
}

/// Standing on the south side of the eastern annual beds, looking across their blooms.
pub fn flowerbed_camera(world: &crate::World, aspect: f32, far: f32) -> Camera {
    let [x,z] = groundscale::plan([-3550.38,675.38]);
    let [tx,tz] = groundscale::plan([-3551.04,673.28]);
    let eye = Vec3::new(x as f32,(path_elevation(world,x,z)+f64::from(crate::bench::EYE_HEIGHT_M)) as f32,z as f32);
    let target = Vec3::new(tx as f32,(path_elevation(world,tx,tz)+0.44) as f32,tz as f32);
    crate::bench::look_at(eye,target,far,aspect,GAME_FOV_Y_DEG)
}

fn conservatory_interior_cameras(world: &crate::World) -> eo_landmarks::conservatory::InteriorCameras {
    if let Some(cams) = world.park.as_ref().and_then(|p| p.conservatory_cameras) {
        return cams;
    }
    let ground = |x, z| {
        world.street.as_ref().map_or_else(
            || world.elevation.ground(x, z),
            |s| s.world.surface_at(x, z, None).max(s.world.carpet_y(x, z)),
        )
    };
    let ring: Vec<[f64; 2]> = world
        .city
        .buildings
        .iter()
        .find(|b| b.id.trim_start_matches("sf-building-") == eo_landmarks::conservatory::RECORD_ID)
        .expect("Conservatory of Flowers building footprint")
        .ring
        .iter()
        .map(|p| p.map(f64::from))
        .collect();
    eo_landmarks::conservatory::interior_cameras(&ring, &ground)
}

fn look_at_v3(eye: [f64; 3], target: [f64; 3], aspect: f32, far: f32) -> Camera {
    crate::bench::look_at(
        Vec3::new(eye[0] as f32, eye[1] as f32, eye[2] as f32),
        Vec3::new(target[0] as f32, target[1] as f32, target[2] as f32),
        far,
        aspect,
        GAME_FOV_Y_DEG,
    )
}

/// Eye-level inside the South Vestibule / Palm Dome looking across the central
/// octagonal lily basin and up into the soaring Victorian glass dome.
pub fn conservatory_interior_camera(world: &crate::World, aspect: f32, far: f32) -> Camera {
    let cam = conservatory_interior_cameras(world).palm_dome;
    look_at_v3(cam.eye, cam.target, aspect, far)
}

/// Eye-level inside the West Aquatic Plants wing looking along the brick aisle,
/// Victoria amazonica lily pool, mossy rockery, and arched Victorian ribs.
pub fn conservatory_wing_camera(world: &crate::World, aspect: f32, far: f32) -> Camera {
    let cam = conservatory_interior_cameras(world).west_wing;
    look_at_v3(cam.eye, cam.target, aspect, far)
}

/// Eye-level inside the East Potted Plants wing looking along the brick aisle
/// and stepped Victorian redwood staging benches.
pub fn conservatory_east_wing_camera(world: &crate::World, aspect: f32, far: f32) -> Camera {
    let cam = conservatory_interior_cameras(world).east_wing;
    look_at_v3(cam.eye, cam.target, aspect, far)
}

/// Eye-level camera inside the Dutch Windmill ground chamber looking past the
/// foreground oak posts toward the central iron-banded drive shaft, spoked wooden
/// crown gearwheel, brick hearth, timber staircase, and arched daylight windows.
pub fn windmill_interior_camera(world: &crate::World, aspect: f32, far: f32) -> Camera {
    let cam = world.park.as_ref().map(|p| p.windmill_camera).unwrap_or_else(|| {
        let ground = |x, z| {
            let base = world.street.as_ref().map_or_else(
                || world.elevation.ground(x, z),
                |s| s.world.surface_at(x, z, None).max(s.world.carpet_y(x, z)),
            );
            world
                .street
                .as_ref()
                .and_then(|s| Preview::drawn_street_max_y(&s.world, x, z))
                .map_or(base, |y| base.max(y))
        };
        eo_landmarks::park_buildings::dutch_windmill_camera(&world.city, &ground)
            .expect("Dutch Windmill footprint")
    });
    look_at_v3(cam.eye, cam.target, aspect, far)
}

/// Eye-level close-up across Blue Heron Lake framing a historic arched stone footbridge
/// from the sunlit south/west channel side so sculpted voussoirs, keystone, 4K masonry,
/// cobble deck edge, arch soffit, and capillary waterline darkening fill the frame cleanly.
fn bridge_closeup_camera(
    world: &crate::World,
    street_id: &str,
    fallback_mid: [f64; 2],
    side_dist_m: f64,
    along_offset_m: f64,
    eye_over_water_m: f64,
    target_over_water_m: f64,
    fov_y_deg: f32,
    aspect: f32,
    far: f32,
) -> Camera {
    let ends = world
        .street
        .as_ref()
        .and_then(|s| {
            s.world
                .city
                .segments
                .iter()
                .find(|seg| seg.street_id.as_deref() == Some(street_id))
                .and_then(|seg| Some([*seg.points.first()?, *seg.points.last()?]))
        })
        .unwrap_or_else(|| {
            let [mx, mz] = groundscale::plan(fallback_mid);
            [[mx - 7.0, mz], [mx + 7.0, mz]]
        });
    let [a, b] = ends;
    let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
    let d = [b[0] - a[0], b[1] - a[1]];
    let len = d[0].hypot(d[1]).max(1e-6);
    let along = [d[0] / len, d[1] / len];
    // Pick the normal pointing toward sunlit south (+z), breaking ties toward west (-x).
    let mut side = [-along[1], along[0]];
    if side[1] < -0.15 || (side[1].abs() <= 0.15 && side[0] > 0.0) {
        side = [-side[0], -side[1]];
    }
    let ex = mid[0] + side[0] * side_dist_m + along[0] * along_offset_m;
    let ez = mid[1] + side[1] * side_dist_m + along[1] * along_offset_m;
    let water_y = world
        .park
        .as_ref()
        .and_then(|p| p.site.lake_level_at(mid[0], mid[1]).or_else(|| p.site.lake_level_at(ex, ez)))
        .unwrap_or_else(|| world.elevation.ground(mid[0], mid[1]));
    let eye = Vec3::new(ex as f32, (water_y + eye_over_water_m) as f32, ez as f32);
    let target = Vec3::new(mid[0] as f32, (water_y + target_over_water_m) as f32, mid[1] as f32);
    crate::bench::look_at(eye, target, far, aspect, fov_y_deg)
}

/// Close-up oblique view of the 1893 Rustic Stone Bridge across Blue Heron Lake's south channel
/// (framing rusticated red-chert voussoirs, keystone, red-brick vaulted soffit, and waterline moss).
pub fn rustic_bridge_camera(world: &crate::World, aspect: f32, far: f32) -> Camera {
    bridge_closeup_camera(
        world,
        BRIDGE_WAYS[0].0,
        RUSTIC_BRIDGE,
        11.5,
        -4.0,
        2.35,
        1.55,
        52.0,
        aspect,
        far,
    )
}

/// Close-up oblique view of the 1895 Roman Bridge across Blue Heron Lake's north channel
/// (framing classical dressed sandstone voussoirs, belt course, molded parapet cornice, and waterline).
pub fn roman_bridge_camera(world: &crate::World, aspect: f32, far: f32) -> Camera {
    bridge_closeup_camera(
        world,
        BRIDGE_WAYS[1].0,
        [-5032.0, 998.0],
        11.5,
        -3.5,
        2.30,
        1.45,
        52.0,
        aspect,
        far,
    )
}

/// The matched duck-view camera beside the east bank of North Lake.
pub fn north_bank_camera(world: &crate::World, aspect: f32, far: f32) -> Camera {
    let [x,z] = groundscale::plan([-7261.56556215263,919.2475521067752]);
    let [tx,tz] = groundscale::plan([-7265.35,924.3]);
    let eye = Vec3::new(x as f32,groundscale::lift(18.600491513859115) as f32,z as f32);
    let level = world.park.as_ref().and_then(|p| p.site.lake_level_at(tx,tz))
        .unwrap_or_else(|| world.elevation.ground(tx,tz));
    let target = Vec3::new(tx as f32,(level+0.15) as f32,tz as f32);
    crate::bench::look_at(eye, target, far, aspect, GAME_FOV_Y_DEG)
}

pub fn cameras(world: &crate::World, aspect: f32, far: f32) -> [(&'static str, Camera); 2] {
    // Span Ocean Beach to Stanyan Street with north at the top of the frame.
    // The height follows the horizontal scale to keep the same framing at 1:1.
    let [x, z] = groundscale::plan32([-5500.0, 900.0]);
    let eye = Vec3::new(
        x,
        3200.0 * crate::bench::gsf(),
        z + 620.0 * crate::bench::gsf(),
    );
    let overview =
        crate::bench::look_at(eye, Vec3::new(x, 35.0, z), far.max(6500.0), aspect, 58.0);
    let (feet, _) = lakeshore(world);
    let [tx, tz] = groundscale::plan(RUSTIC_BRIDGE);
    let target_ground = world.elevation.ground(tx, tz);
    let eye = (feet + DVec3::Y * f64::from(crate::bench::EYE_HEIGHT_M)).as_vec3();
    let target = Vec3::new(tx as f32, target_ground as f32 + 1.2, tz as f32);
    let first_person = crate::bench::look_at(eye, target, far, aspect, GAME_FOV_Y_DEG);
    [("birds-eye", overview), ("first-person", first_person)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::DataPaths;
    use eo_player::street_ground::StreetGround;
    use eo_player::world::layer;
    use eo_player::{BuildingSet, CollisionWorld, Player, StepInput};

    fn park_test_ground(options: SiteOptions) -> (Arc<ParkGround>, Arc<StreetGround>) {
        let paths = DataPaths::discover().unwrap();
        let city = City::load(&paths).unwrap();
        let elevation = Arc::new(ElevationGrid::load(&paths).unwrap());
        let streets = Arc::new(StreetGround::build(&city, elevation.clone()).unwrap());
        let (park, _) = Preview::build(
            &paths.repo_root,
            &city,
            &elevation,
            None,
            Some(&streets.world),
            options,
        )
        .unwrap();
        (
            Arc::new(ParkGround {
                base: streets.clone(),
                park: Arc::new(park),
            }),
            streets,
        )
    }

    #[test]
    fn standing_player_crosses_both_mapped_edges_of_the_upper_track() {
        let (ground, streets) = park_test_ground(SiteOptions {
            water: true,
            ground_cover: false,
            habitat: false,
            margins: true,
            polo_track: true,
            cycle_alignment: true,
            cycle_grade: true,
            cycle_verge: true,
            upper_track: true,
            upper_wear: true,
            verge_life: false,
            turf_fibres: true,
            polo_hedge: false,
            canopy: false,
            conservatory: false,
            flower_detail: false,
            bed_edges: false,
            bank_relief: true,
            bank_flowers: false,
            birds: false,
            trails: true,
            widths: true,
            lake_optics: false,
        });
        let track = ground.park.upper_track.as_ref().unwrap();
        // Across the measured north straight, from the playing-field bank to
        // the outer turf. Use the same triangles sampled for terrain drawing.
        let [cx, cz] = groundscale::plan([-6491.39491, 991.50386]);
        let outward = DVec3::new(-0.350, 0.0, -0.937).normalize();
        let centre = DVec3::new(cx, 0.0, cz);
        let reach = 7.5 * groundscale::scale();
        let start = centre - outward * reach;
        let vertex = |x, z| {
            let base = f64::from(streets.world.carpet_vertex(x as f32, z as f32));
            ground.park.ground_y(x, z, base)
        };
        let drawn = |p: DVec3| ground.park.terrain_patches.ground(p.x, p.z, &vertex);
        let mut world = CollisionWorld::new(ground.clone(), Arc::new(BuildingSet::new(vec![], 0.0)), 2);
        world.load_blocking(centre, reach + 10.0);
        let mut player = Player::new(start + DVec3::Y * world.surface_y(start.x, start.z), outward.x.atan2(outward.z));
        assert!((player.character.half_extent_y() * 2.0 - 1.80).abs() < 1e-6);
        let input = StepInput { move_y: 1.0, ..Default::default() };
        let mut was_inside = track.contains(start.x, start.z);
        assert!(!was_inside);
        let mut changes = 0;
        let mut max_error = 0.0_f64;
        let mut distance = 0.0;
        for _ in 0..900 {
            player.fixed_step(&mut world, &input);
            let feet = player.character.feet();
            distance = (feet - start).dot(outward);
            max_error = max_error.max((feet.y - drawn(feet)).abs());
            let inside = track.contains(feet.x, feet.z);
            if inside != was_inside {
                changes += 1;
                was_inside = inside;
            }
            if distance >= 2.0 * reach {
                break;
            }
        }
        assert!(distance >= 2.0 * reach && changes == 2 && !was_inside,
                "walk travelled {distance:.3} m and crossed {changes} track edges");
        assert!(max_error < 0.12, "feet diverged from the visible surface by {max_error:.3} m");
        eprintln!("upper track crossing: {distance:.3} m on foot, {changes} mapped edges, greatest feet-to-drawn-ground difference {max_error:.3} m");
    }

    #[test]
    fn standing_player_can_cross_the_rustic_stone_bridge() {
        let (ground, streets) = park_test_ground(SiteOptions {
            habitat: false,
            margins: false,
            polo_track: false,
            cycle_alignment: false,
            cycle_grade: false,
            cycle_verge: false,
            upper_track: false,
            upper_wear: false,
            verge_life: false,
            turf_fibres: false,
            polo_hedge: false,
            flower_detail: false,
            bed_edges: false,
            bank_relief: false,
            bank_flowers: false,
            birds: false,
            ground_cover: false,
            water: true,
            canopy: false,
            conservatory: false,
            trails: false,
            widths: false,
            lake_optics: false,
        });
        let way = streets
            .world
            .city
            .segments
            .iter()
            .find(|s| s.street_id.as_deref() == Some(BRIDGE_WAYS[0].0))
            .unwrap();
        let at = |p: [f64; 2]| DVec3::new(p[0], 0.0, p[1]);
        let a = at(way.points[0]);
        let b = at(*way.points.last().unwrap());
        let span = a.distance(b);
        let direction = (b - a).normalize();
        let mut world = CollisionWorld::new(ground, Arc::new(BuildingSet::new(vec![], 0.0)), 2);
        world.load_blocking(a.lerp(b, 0.5), span + 8.0);
        let walk_height = |world: &CollisionWorld, p: DVec3| {
            let from = DVec3::new(p.x, world.floor_y(p.x, p.z) + 9.0, p.z);
            world
                .raycast(from, DVec3::NEG_Y, 12.0, layer::STREET, None)
                .expect("continuous walkable bridge deck")
                .point
                .y
        };
        for t in [0.1, 0.3, 0.5, 0.7, 0.9] {
            let point = a.lerp(b, t);
            assert!(walk_height(&world, point) >= world.floor_y(point.x, point.z) - 0.02);
        }
        let mut start = a.lerp(b, 0.08);
        start.y = walk_height(&world, start);
        let mut player = Player::new(start, direction.x.atan2(direction.z));
        assert!((player.character.half_extent_y() * 2.0 - 1.8).abs() < 1e-6);
        let input = StepInput {
            move_y: 1.0,
            ..Default::default()
        };
        // Allow for acceleration and the arch at either supported map scale.
        let budget =
            span * 1.4 / (eo_player::tuning::speed::WALK_MPS * eo_player::tuning::FIXED_STEP_S);
        for _ in 0..budget.ceil() as usize {
            player.fixed_step(&mut world, &input);
            let feet = player.character.feet();
            if (feet - a).dot(direction) >= span * 0.91 {
                assert!((feet.y - walk_height(&world, feet)).abs() < 0.15);
                return;
            }
        }
        let feet = player.character.feet();
        let ahead = feet + direction * 0.5;
        panic!(
            "player stopped at {feet:?} crossing a {span:.2} m bridge: floor {:.3}, surface {:.3}, half a metre ahead floor {:.3}, surface {:.3}",
            world.floor_y(feet.x, feet.z),
            walk_height(&world, feet),
            world.floor_y(ahead.x, ahead.z),
            walk_height(&world, ahead),
        );
    }
    #[test]
    fn standing_player_can_climb_the_valley_steps_beside_the_handrail() {
        let (ground, _) = park_test_ground(SiteOptions {
            habitat: false,
            margins: false,
            polo_track: false,
            cycle_alignment: false,
            cycle_grade: false,
            cycle_verge: false,
            upper_track: false,
            upper_wear: false,
            verge_life: false,
            turf_fibres: false,
            polo_hedge: false,
            flower_detail: false,
            bed_edges: false,
            bank_relief: false,
            bank_flowers: false,
            birds: false,
            ground_cover: false,
            water: true,
            canopy: true,
            conservatory: true,
            trails: true,
            widths: false,
            lake_optics: true,
        });
        let map = |x, z| {
            let [x, z] = groundscale::plan([x, z]);
            DVec3::new(x, 0.0, z)
        };
        let a = map(-3588.72, 644.9);
        let b = map(-3590.15, 634.0);
        let direction = (b - a).normalize();
        let mut world = CollisionWorld::new(ground, Arc::new(BuildingSet::new(vec![], 0.0)), 2);
        world.load_blocking(a.lerp(b, 0.5), a.distance(b) + 8.0);
        let floor = |world: &CollisionWorld, p: DVec3| {
            let origin = DVec3::new(p.x, world.floor_y(p.x, p.z) + 5.0, p.z);
            world
                .raycast(origin, DVec3::NEG_Y, 8.0, layer::STREET, None)
                .expect("walkable stairs and landings")
                .point
                .y
        };
        let start = DVec3::new(a.x, floor(&world, a), a.z);
        let mut player = Player::new(start, direction.x.atan2(direction.z));
        let input = StepInput {
            move_y: 1.0,
            ..Default::default()
        };
        let span = a.distance(b);
        let budget = (span * 1.8
            / (eo_player::tuning::speed::WALK_MPS * eo_player::tuning::FIXED_STEP_S))
            .ceil();
        for _ in 0..budget as usize {
            player.fixed_step(&mut world, &input);
            let feet = player.character.feet();
            if (feet - a).dot(direction) >= span {
                assert!(feet.y > start.y + 1.0);
                assert!((feet.y - floor(&world, feet)).abs() < 0.17);
                return;
            }
        }
        let feet = player.character.feet();
        panic!(
            "the standing player stopped on the Valley steps at {feet:?}, floor {}",
            floor(&world, feet)
        );
    }

    fn walk_to_waypoint(
        player: &mut Player,
        world: &mut CollisionWorld,
        target: DVec3,
        min_floor_y: f64,
        label: &str,
    ) {
        let start = player.character.feet();
        let dist = (target.x - start.x).hypot(target.z - start.z);
        let budget = ((dist * 3.0 + 4.0)
            / (eo_player::tuning::speed::WALK_MPS * eo_player::tuning::FIXED_STEP_S))
            .ceil() as usize;
        for _ in 0..budget {
            let feet = player.character.feet();
            assert!(
                feet.y >= min_floor_y - 0.35,
                "{label}: player fell below walkable floor (feet.y={:.3} < min={:.3}) at {feet:?}",
                feet.y,
                min_floor_y
            );
            let dx = target.x - feet.x;
            let dz = target.z - feet.z;
            if dx.hypot(dz) <= 0.40 {
                return;
            }
            player.yaw = dx.atan2(dz);
            let input = StepInput {
                move_y: 1.0,
                ..Default::default()
            };
            player.fixed_step(world, &input);
        }
        let feet = player.character.feet();
        panic!(
            "{label}: standing player stopped at {feet:?} (dist {:.2} m from target {target:?}, grounded={})",
            (target.x - feet.x).hypot(target.z - feet.z),
            player.character.grounded,
        );
    }

    #[test]
    fn standing_player_walks_into_dutch_and_murphy_windmills() {
        let paths = DataPaths::discover().unwrap();
        let city = City::load(&paths).unwrap();
        let elevation = Arc::new(ElevationGrid::load(&paths).unwrap());
        let streets = Arc::new(StreetGround::build(&city, elevation.clone()).unwrap());
        let (park, _) = Preview::build(
            &paths.repo_root,
            &city,
            &elevation,
            None,
            Some(&streets.world),
            SiteOptions {
                water: false,
                ground_cover: false,
                habitat: false,
                margins: false,
                polo_track: false,
                cycle_alignment: false,
                cycle_grade: false,
                cycle_verge: false,
                upper_track: false,
                upper_wear: false,
                verge_life: false,
                turf_fibres: false,
                polo_hedge: false,
                canopy: false,
                conservatory: false,
                flower_detail: false,
                bed_edges: false,
                bank_relief: false,
                bank_flowers: false,
                birds: false,
                trails: false,
                widths: false,
                lake_optics: false,
            },
        )
        .unwrap();
        let park = Arc::new(park);
        let lift = eo_assets::placement::PlacementConstants::load()
            .unwrap()
            .construction_lift_m;
        let mut buildings = BuildingSet::from_city(&city, lift);
        park.exclude_walkable_buildings(&city, &mut buildings);
        let ground = Arc::new(ParkGround {
            base: streets.clone(),
            park: park.clone(),
        });
        let mut world = CollisionWorld::new(ground, Arc::new(buildings), 2);
        let surface_ground = |x: f64, z: f64| {
            let base = streets
                .world
                .surface_at(x, z, None)
                .max(streets.world.carpet_y(x, z));
            Preview::drawn_street_max_y(&streets.world, x, z).map_or(base, |y| base.max(y))
        };
        let interiors =
            eo_landmarks::park_buildings::windmill_interiors(&city, &surface_ground).unwrap();
        assert_eq!(interiors.len(), 2);
        assert!(
            !park.excluded_buildings.contains(&eo_landmarks::conservatory::RECORD_ID),
            "Conservatory footprint must remain solid when --park-conservatory is off"
        );

        for wm in interiors {
            let outside = DVec3::from_array(wm.entry_outside);
            world.load_blocking(outside, 24.0);
            let start_y = world.surface_y(outside.x, outside.z);
            let mut player = Player::new(DVec3::new(outside.x, start_y, outside.z), 0.0);
            assert!((player.character.half_extent_y() * 2.0 - 1.80).abs() < 1e-6);

            let min_y = start_y.min(wm.floor_y);
            walk_to_waypoint(
                &mut player,
                &mut world,
                DVec3::from_array(wm.entry_threshold),
                min_y,
                &format!("{}: approach threshold", wm.name),
            );
            walk_to_waypoint(
                &mut player,
                &mut world,
                DVec3::from_array(wm.chamber_south),
                wm.floor_y,
                &format!("{}: enter south chamber", wm.name),
            );
            assert!(
                (player.character.feet().y - wm.floor_y).abs() < 0.12,
                "{}: feet {:.3} diverged from chamber floor {:.3}",
                wm.name,
                player.character.feet().y,
                wm.floor_y
            );
            walk_to_waypoint(
                &mut player,
                &mut world,
                DVec3::from_array(wm.chamber_west),
                wm.floor_y,
                &format!("{}: walk around drive shaft west", wm.name),
            );
            walk_to_waypoint(
                &mut player,
                &mut world,
                DVec3::from_array(wm.chamber_north),
                wm.floor_y,
                &format!("{}: reach north chamber", wm.name),
            );
            assert!(
                (player.character.feet().y - wm.floor_y).abs() < 0.12,
                "{}: feet {:.3} diverged from chamber floor {:.3} at north side",
                wm.name,
                player.character.feet().y,
                wm.floor_y
            );
            eprintln!(
                "{}: standing player walked smoothly outside -> threshold -> south -> west -> north at floor y={:.3} m",
                wm.name,
                player.character.feet().y
            );
        }
    }

    #[test]
    fn standing_player_walks_from_valley_steps_into_conservatory_dome_and_wings() {
        let paths = DataPaths::discover().unwrap();
        let city = City::load(&paths).unwrap();
        let elevation = Arc::new(ElevationGrid::load(&paths).unwrap());
        let streets = Arc::new(StreetGround::build(&city, elevation.clone()).unwrap());
        let (park, _) = Preview::build(
            &paths.repo_root,
            &city,
            &elevation,
            None,
            Some(&streets.world),
            SiteOptions {
                water: true,
                ground_cover: false,
                habitat: false,
                margins: false,
                polo_track: false,
                cycle_alignment: false,
                cycle_grade: false,
                cycle_verge: false,
                upper_track: false,
                upper_wear: false,
                verge_life: false,
                turf_fibres: false,
                polo_hedge: false,
                canopy: false,
                conservatory: true,
                flower_detail: false,
                bed_edges: false,
                bank_relief: false,
                bank_flowers: false,
                birds: false,
                trails: true,
                widths: false,
                lake_optics: false,
            },
        )
        .unwrap();
        let park = Arc::new(park);
        assert!(
            park.excluded_buildings
                .contains(&eo_landmarks::conservatory::RECORD_ID),
            "Conservatory footprint must be excluded from BuildingSet when --park-conservatory is active"
        );
        let lift = eo_assets::placement::PlacementConstants::load()
            .unwrap()
            .construction_lift_m;
        let mut buildings = BuildingSet::from_city(&city, lift);
        park.exclude_walkable_buildings(&city, &mut buildings);
        let ground = Arc::new(ParkGround {
            base: streets.clone(),
            park: park.clone(),
        });
        let mut world = CollisionWorld::new(ground, Arc::new(buildings), 2);

        let conservatory_ring: Vec<[f64; 2]> = city
            .buildings
            .iter()
            .find(|b| {
                b.id.trim_start_matches("sf-building-") == eo_landmarks::conservatory::RECORD_ID
            })
            .unwrap()
            .ring
            .iter()
            .map(|p| p.map(f64::from))
            .collect();
        let surface_ground = |x: f64, z: f64| {
            streets
                .world
                .surface_at(x, z, None)
                .max(streets.world.carpet_y(x, z))
        };
        let ci = eo_landmarks::conservatory::interior_collision(&conservatory_ring, &surface_ground);

        // Start at the top of the 18 Conservatory Valley steps and walk straight across
        // the upper terrace landing, up the entrance steps through the open South Vestibule
        // double doors, into the Central Palm Dome, around the central lily basin into the
        // West Aquatic Plants wing, and back across the Palm Dome into the East Wing!
        let [sx, sz] = groundscale::plan([-3590.15, 634.0]);
        let valley_top = DVec3::new(sx, 0.0, sz);
        world.load_blocking(DVec3::from_array(ci.palm_dome_south), 64.0);
        let start_y = world.surface_y(valley_top.x, valley_top.z);
        let mut player = Player::new(DVec3::new(valley_top.x, start_y, valley_top.z), 0.0);
        assert!((player.character.half_extent_y() * 2.0 - 1.80).abs() < 1e-6);

        let approach_min = start_y.min(ci.entry_outside[1]).min(ci.floor_y);
        let legs: [(&str, DVec3, f64, bool); 9] = [
            ("conservatory approach outside", DVec3::from_array(ci.entry_outside), approach_min, false),
            ("through open South Vestibule doors", DVec3::from_array(ci.entry_vestibule), approach_min, true),
            ("enter Central Palm Dome south", DVec3::from_array(ci.palm_dome_south), ci.floor_y, true),
            ("circle Palm Dome west of lily basin", DVec3::from_array(ci.palm_dome_west), ci.floor_y, true),
            ("enter West Aquatic Plants wing", DVec3::from_array(ci.west_wing), ci.floor_y, true),
            ("return to Palm Dome west", DVec3::from_array(ci.palm_dome_west), ci.floor_y, true),
            ("return to Palm Dome south", DVec3::from_array(ci.palm_dome_south), ci.floor_y, true),
            ("circle Palm Dome east of lily basin", DVec3::from_array(ci.palm_dome_east), ci.floor_y, true),
            ("enter East Potted Plants wing", DVec3::from_array(ci.east_wing), ci.floor_y, true),
        ];
        for (label, target, min_y, check_floor) in legs {
            walk_to_waypoint(&mut player, &mut world, target, min_y, label);
            if check_floor {
                let feet = player.character.feet();
                assert!(
                    (feet.y - ci.floor_y).abs() < 0.16,
                    "{label}: feet y={:.3} diverged from Conservatory floor {:.3} at {feet:?}",
                    feet.y,
                    ci.floor_y
                );
            }
        }
        eprintln!(
            "conservatory walkthrough: standing player walked Valley stair top -> open vestibule -> Palm Dome -> West Wing -> East Wing at floor y={:.3} m",
            player.character.feet().y
        );
    }

    #[test]
    fn bridge_closeup_cameras_frame_both_historic_arches_over_open_water() {
        let paths = DataPaths::discover().unwrap();
        let city = City::load(&paths).unwrap();
        let elevation = Arc::new(ElevationGrid::load(&paths).unwrap());
        let streets = Arc::new(StreetGround::build(&city, elevation.clone()).unwrap());
        let (park, structures) = Preview::build(
            &paths.repo_root,
            &city,
            &elevation,
            None,
            Some(&streets.world),
            SiteOptions {
                water: true,
                ground_cover: false,
                habitat: false,
                margins: true,
                polo_track: false,
                cycle_alignment: false,
                cycle_grade: false,
                cycle_verge: false,
                upper_track: false,
                upper_wear: false,
                verge_life: false,
                turf_fibres: false,
                polo_hedge: false,
                canopy: false,
                conservatory: false,
                flower_detail: false,
                bed_edges: false,
                bank_relief: true,
                bank_flowers: false,
                birds: false,
                trails: false,
                widths: false,
                lake_optics: true,
            },
        )
        .unwrap();
        let park = Arc::new(park);
        let park_water = park.clone();
        streets
            .world
            .set_ground_water(Arc::new(move |x, z| park_water.suppresses_street_ground(x, z)));
        let shore_stones = structures
            .iter()
            .find(|s| s.name == "golden-gate-park:shore-stone")
            .expect("Blue Heron Lake shore stones");
        for (street_id, label, side_dist, along_off) in [
            (BRIDGE_WAYS[0].0, "rustic", 11.5, -4.0),
            (BRIDGE_WAYS[1].0, "roman", 11.5, -3.5),
        ] {
            let seg = streets
                .world
                .city
                .segments
                .iter()
                .find(|s| s.street_id.as_deref() == Some(street_id))
                .expect("bridge street segment");
            let a = *seg.points.first().unwrap();
            let b = *seg.points.last().unwrap();
            let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
            let d = [b[0] - a[0], b[1] - a[1]];
            let len = d[0].hypot(d[1]);
            let along = [d[0] / len, d[1] / len];
            let mut side = [-along[1], along[0]];
            if side[1] < -0.15 || (side[1].abs() <= 0.15 && side[0] > 0.0) {
                side = [-side[0], -side[1]];
            }
            let ex = mid[0] + side[0] * side_dist + along[0] * along_off;
            let ez = mid[1] + side[1] * side_dist + along[1] * along_off;
            let water_mid = park.site.lake_level_at(mid[0], mid[1]);
            let water_eye = park.site.lake_level_at(ex, ez);
            let ground_eye = park.ground_y(ex, ez, elevation.ground(ex, ez));
            let opp_x = mid[0] - side[0] * side_dist + along[0] * along_off;
            let opp_z = mid[1] - side[1] * side_dist + along[1] * along_off;
            let water_opp = park.site.lake_level_at(opp_x, opp_z);
            eprintln!(
                "{label}: a={a:?} b={b:?} len={len:.2}m mid={mid:?} along=({:.3},{:.3}) side=({:.3},{:.3}) eye=({ex:.2},{ez:.2}) water_mid={water_mid:?} water_eye={water_eye:?} ground_eye={ground_eye:.2} water_opp={water_opp:?}",
                along[0], along[1], side[0], side[1]
            );
            assert!(water_mid.is_some(), "{label} midpoint should sit over Blue Heron Lake");
            assert!(
                water_eye.is_some(),
                "{label} camera eye ({ex:.2}, {ez:.2}) should sit over open Blue Heron Lake water (opp={water_opp:?})"
            );
            // Verify zero uncarved street ground_overlay triangles hover over Blue Heron Lake
            // or the sculpted bridge shorelines.
            let ck = eo_street::tile_key(mid[0], mid[1]);
            let mut leaked_overlay = 0usize;
            for dj in -1..=1 {
                for di in -1..=1 {
                    let ov = streets.world.ground_overlay((ck.0 + di, ck.1 + dj));
                    for tri in ov.indices.chunks_exact(3) {
                        let pts = [0, 1, 2].map(|k| ov.positions[tri[k] as usize]);
                        let cx = f64::from(pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
                        let cz = f64::from(pts[0][2] + pts[1][2] + pts[2][2]) / 3.0;
                        if (cx - mid[0]).hypot(cz - mid[1]) <= 26.0
                            && (park.site.lake_level_at(cx, cz).is_some()
                                || park.site.near_lake(cx, cz, 4.5)
                                || park.site.near_bridge(cx, cz, 3.5))
                        {
                            leaked_overlay += 1;
                        }
                    }
                }
            }
            assert_eq!(
                leaked_overlay, 0,
                "{label}: uncarved street ground_overlay leaked {leaked_overlay} triangles onto Blue Heron Lake / bridge bank"
            );
            // Verify shoreline boulder armor is placed along BOTH Rustic & Roman bridge banks.
            let near_stones = shore_stones
                .mesh
                .positions
                .chunks_exact(3)
                .filter(|p| (f64::from(p[0]) - mid[0]).hypot(f64::from(p[2]) - mid[1]) <= 22.0)
                .count();
            assert!(
                near_stones >= 60,
                "{label}: expected shoreline boulders hugging bridge banks, got only {near_stones} vertices"
            );
        }
    }
}
