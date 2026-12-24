//! `--yard-detail` (off by default; `--no-yard-detail`): the rear-yard fences
//! the yard survey measured on the lot lines (eo-props `yards.rs`), as one
//! block of the props' instance arena, uploaded once like the moored boats
//! (no street tile holds them: the props' tiles stop at `props::LOAD_M`, the
//! fences are drawn to eo-render `props_yards::FENCE_FAR_M`, so an aerial view
//! has them). Each fence is cut into pieces that follow the drawn ground,
//! left out where the drawn street, a drawn building or the sea holds them.
//! The yards' shrubs and bed plants (eo-props `yards::plants`, with the survey's
//! canopy map; `--no-yard-plants` leaves them out) join the same block; their
//! trees are planted with the measured trees (props.rs `cook`, main.rs's far trees).
//! The yards' ground is the terrain shader's (eo-render `yards.rs`).
//! (`--house-plans`) A plan's own fences (`set_plan_fences`, fitted to a house by
//! house_items.rs) are cut and drawn by the same code and join the block (`plan_update`).

use eo_player::solids::{LateSolids, SolidBox, SolidSource, TileSolids};
use eo_player::world::TileKey;
use eo_props::PropsWorld;
use eo_props::yards::{BoardRun, Fence, FencePiece, SpanWear, board_runs, solid_boxes};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib2 as lib2;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

/// Whether the measured fences stop a body: with `--solid-traffic`, or once a house plan is
/// asked for by id (`--house-plans <id>`), whose yard can be walked in.
pub fn fences_are_solid() -> bool {
    eo_player::moving_solids::solid_traffic() || eo_kit::house_plans::asked_plan().is_some()
}

/// (`fences_are_solid`) The slot the fences' boxes go into once they are cut for drawing, for
/// the collision tiles (`play.rs` `collision_world`), which cook again with them.
pub fn fence_slot() -> &'static LateSolids {
    static SLOT: OnceLock<LateSolids> = OnceLock::new();
    SLOT.get_or_init(LateSolids::new)
}

/// The drawn fences' pieces as boxes, by the collision tile their middle is in.
#[derive(Default)]
struct FenceSolids(HashMap<TileKey, Vec<SolidBox>>);

impl FenceSolids {
    /// A piece as its boards stand, open where one is gone: each box is level, so on a grade it
    /// reaches from the lower end's foot to the higher end's top.
    fn push(&mut self, p: &eo_props::yards::FencePiece, runs: &[BoardRun], lean: f64) {
        let boxes = solid_boxes(p, runs, lean).into_iter().map(|b| SolidBox { center: b.center, half: b.half, yaw: b.yaw, support: false });
        self.0.entry(TileKey::of(p.pos[0], p.pos[2])).or_default().extend(boxes);
    }
}

impl SolidSource for FenceSolids {
    fn tile(&self, key: TileKey, _buildings: &[u32]) -> TileSolids {
        TileSolids { boxes: self.0.get(&key).cloned().unwrap_or_default(), ..Default::default() }
    }

    fn name(&self) -> &'static str {
        "yard_fences"
    }
}

mod backs; // the houses' backs: back stairs, doors, downspouts (`--no-yard-stairs`)

/// The measured fences' pieces and the yards' shrubs and bed plants as prop
/// instances (none without the switch or the survey).
pub fn fence_instances(world: &PropsWorld) -> Vec<GpuPropInstance> {
    // (`--wall-condition`: the fences have aged; off, the pieces as measured)
    let old = eo_kit::condition::enabled();
    let fences = eo_props::yards::fences();
    let mut solid = fences_are_solid().then(FenceSolids::default);
    if let Ok(mut survey) = SURVEY.lock() {
        survey.clear();
    }
    if fences.is_empty() && eo_props::yards::plants().is_empty() {
        // (the tiles wait for the slot: fill it with none)
        if let Some(solid) = solid {
            fence_slot().set(Arc::new(solid));
        }
        return vec![];
    }
    let sw = &world.street;
    let sea = eo_water::SEA_LEVEL_Y;
    let ground = |x: f64, z: f64| world.ground(x, z);
    let blocked = |x: f64, z: f64| sw.buildings.contains(x, z) || sw.paved_at(x, z).is_some() || world.ground(x, z) < sea + 0.3;
    let (mut out, mut drawn, mut measured) = (vec![], 0.0, 0.0);
    for (i, f) in fences.iter().enumerate() {
        measured += (f.b[0] - f.a[0]).hypot(f.b[1] - f.a[1]);
        // the framing's side (the posts and rails face one neighbour; the other sees the boards).
        let side = if (i as u32).wrapping_mul(0x9e37_79b9) >> 31 == 0 { 1.0 } else { -1.0 };
        let pieces = eo_props::yards::pieces(f, &ground, &blocked);
        let wear = old.then(|| SpanWear::of(f));
        for p in &pieces {
            drawn += p.length;
            if let Some(solid) = &mut solid {
                solid.push(p, &board_runs(p, wear.as_ref()), lean_of(wear.as_ref()));
            }
        }
        let framed = eo_props::yards::plants_enabled();
        draw_span(&mut out, &pieces, wear.as_ref(), i as u32, side, framed);
    }
    eprintln!("yards: {} fences in {} pieces, {drawn:.0} m drawn of {measured:.0} m measured (drawn plan; the rest under a drawn building or street)", fences.len(), out.len());
    if let Some(solid) = solid {
        fence_slot().set(Arc::new(solid));
    }
    // the houses' backs first: the plants and objects keep off their stairs.
    let mut backs = vec![];
    let clear = backs::back_instances(world, &mut backs);
    let n = out.len();
    plant_instances(world, &clear, &mut out);
    if out.len() > n {
        eprintln!("yards: {} shrubs and bed plants drawn", out.len() - n);
    }
    let n = out.len();
    item_instances(world, &clear, &mut out);
    if out.len() > n {
        eprintln!("yards: {} objects drawn (with their pots' and beds' plants)", out.len() - n);
    }
    out.append(&mut backs);
    if let Ok(mut survey) = SURVEY.lock() {
        survey.clone_from(&out);
    }
    out
}

/// One span's pieces as instances: the boards and, `framed`, the posts, rails and cap.
/// `line` seeds it, `side` is the framing's (+1: the piece's local +X).
fn draw_span(out: &mut Vec<GpuPropInstance>, pieces: &[FencePiece], wear: Option<&SpanWear>, line: u32, side: f64, framed: bool) {
    let lean = lean_of(wear);
    for (k, p) in pieces.iter().enumerate() {
        let (s, c) = p.yaw.sin_cos();
        for r in board_runs(p, wear) {
            let mut variant = line;
            if wear.is_some() {
                variant |= OLD_BIT;
            }
            if r.fresh {
                variant |= FRESH_BIT;
            }
            out.push(GpuPropInstance {
                pos: [(p.pos[0] + s * r.dz) as f32, (p.pos[1] + p.slope * r.dz - r.drop) as f32, (p.pos[2] + c * r.dz) as f32],
                yaw: p.yaw as f32,
                scale: [eo_props::yards::THICKNESS_M as f32, (p.height - r.top_cut) as f32, r.length as f32],
                model: lib2::YARD_FENCE,
                variant,
                lamp: 0,
                slope: p.slope as f32,
                pad: pack_lean(lean),
            });
        }
        if framed {
            // the posts at each piece's ends, the rails and the cap (`timber`).
            let last = k + 1 == pieces.len() || (pieces[k + 1].pos[0] - p.pos[0]).hypot(pieces[k + 1].pos[2] - p.pos[2]) > 0.5 * (p.length + pieces[k + 1].length) + 0.05;
            timber(out, p, line, side, last, lean, wear.is_none_or(|w| !w.bad()));
        }
    }
}

/// A plan's fence fitted to a house, world metres.
#[derive(Clone, Copy, Debug)]
pub struct PlanLine {
    pub fence: Fence,
    pub rails_in: bool,
    pub age: Option<f64>,
    /// A point of its yard (which way the framing faces).
    pub inside: [f64; 2],
}

/// A plan's span cut into the pieces that are drawn.
struct Span {
    pieces: Vec<FencePiece>,
    wear: Option<SpanWear>,
    side: f64,
}

/// Each house's plan fences, and how often they changed.
struct PlanFences {
    houses: BTreeMap<String, Vec<Span>>,
    revision: u32,
}

static PLAN: Mutex<PlanFences> = Mutex::new(PlanFences { houses: BTreeMap::new(), revision: 0 });
/// What `fence_instances` made: the block's measured part, written again with the plans'.
static SURVEY: Mutex<Vec<GpuPropInstance>> = Mutex::new(Vec::new());
/// Two houses' pieces this near (m), side by side, are the one fence on their shared line;
/// a plan's piece this near a measured fence is left to the measured one.
const SHARED_M: f64 = 0.35;

/// Whether (x, z) lies within `SHARED_M` of the segment a-b.
fn beside(x: f64, z: f64, a: [f64; 2], b: [f64; 2]) -> bool {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let t = (((x - a[0]) * dx + (z - a[1]) * dz) / (dx * dx + dz * dz).max(1e-12)).clamp(0.0, 1.0);
    (x - a[0] - dx * t).hypot(z - a[1] - dz * t) < SHARED_M
}

/// The plan's lines cut on the ground, left out where `blocked` or a measured fence holds
/// them.
fn plan_spans(lines: &[PlanLine], ground: &dyn Fn(f64, f64) -> f64, blocked: &dyn Fn(f64, f64) -> bool, measured: &[Fence], old: bool) -> Vec<Span> {
    let blocked = |x: f64, z: f64| blocked(x, z) || measured.iter().any(|f| beside(x, z, f.a, f.b));
    lines
        .iter()
        .map(|l| {
            let pieces = eo_props::yards::pieces(&l.fence, ground, &blocked);
            let wear = old.then(|| {
                let mut w = SpanWear::of(&l.fence);
                w.age = l.age.unwrap_or(w.age);
                w
            });
            let toward = pieces.first().map_or(1.0, |p| {
                let (s, c) = p.yaw.sin_cos();
                if (l.inside[0] - p.pos[0]) * c - (l.inside[1] - p.pos[2]) * s < 0.0 { -1.0 } else { 1.0 }
            });
            Span { pieces, wear, side: if l.rails_in { toward } else { -toward } }
        })
        .collect()
}

/// Give (or replace) one house's plan fences.
pub fn set_plan_fences(building: &str, lines: &[PlanLine], ground: &dyn Fn(f64, f64) -> f64, blocked: &dyn Fn(f64, f64) -> bool) {
    let spans = plan_spans(lines, ground, blocked, eo_props::yards::fences(), eo_kit::condition::enabled());
    if let Ok(mut plan) = PLAN.lock() {
        plan.houses.insert(building.to_owned(), spans);
        plan.revision = plan.revision.wrapping_add(1);
    }
}

/// The boxes of one house's plan fences, for its collision (house_items.rs `colliders`).
pub fn plan_solids(building: &str) -> Vec<SolidBox> {
    let Ok(plan) = PLAN.lock() else { return vec![] };
    let spans = plan.houses.get(building).into_iter().flatten();
    spans
        .flat_map(|s| {
            s.pieces.iter().flat_map(|p| {
                solid_boxes(p, &board_runs(p, s.wear.as_ref()), lean_of(s.wear.as_ref()))
                    .into_iter()
                    .map(|b| SolidBox { center: b.center, half: b.half, yaw: b.yaw, support: false })
            })
        })
        .collect()
}

/// Every house's plan fences as instances, a shared line's drawn once.
fn draw_plan(houses: &BTreeMap<String, Vec<Span>>, out: &mut Vec<GpuPropInstance>) {
    let mut drawn: Vec<(usize, FencePiece)> = vec![];
    let mut line = 1 << 20;
    for (house, spans) in houses.values().enumerate() {
        for span in spans {
            let shared = |p: &FencePiece| {
                drawn.iter().any(|(other, q)| {
                    let (s, c) = q.yaw.sin_cos();
                    let h = 0.5 * q.length;
                    *other != house
                        && (p.yaw - q.yaw).cos().abs() > 0.95
                        && beside(p.pos[0], p.pos[2], [q.pos[0] - s * h, q.pos[2] - c * h], [q.pos[0] + s * h, q.pos[2] + c * h])
                })
            };
            let pieces: Vec<FencePiece> = span.pieces.iter().filter(|p| !shared(p)).copied().collect();
            draw_span(out, &pieces, span.wear.as_ref(), line, span.side, true);
            drawn.extend(pieces.into_iter().map(|p| (house, p)));
            line += 1;
        }
    }
}

/// The whole block again (measured, then the plans'), when a plan's fences came since `seen`.
pub fn plan_update(seen: &mut u32) -> Option<Vec<GpuPropInstance>> {
    let plan = PLAN.lock().ok()?;
    if plan.revision == *seen {
        return None;
    }
    *seen = plan.revision;
    let mut out = SURVEY.lock().ok()?.clone();
    draw_plan(&plan.houses, &mut out);
    Some(out)
}

/// How far a span's fence leans as drawn (sideways run per metre of height).
fn lean_of(wear: Option<&SpanWear>) -> f64 {
    wear.filter(|_| eo_props::yards::LEAN_DRAWN).map_or(0.0, |w| w.lean)
}

/// The lean in the instance's `pad` word (snorm16 x 4, as a tree's; 0 plumb).
fn pack_lean(lean: f64) -> u32 {
    ((lean / 4.0).clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32
}

/// The yards' objects (eo-props `yards::items`; `--no-yard-objects` none) as the
/// library's yard models (eo-render props_lib2 `yard_items`): a cart row as two
/// or three carts side by side in a shuffled order, a pot and a half barrel each
/// at its own size with a garden shrub in it, a raised bed with a few small
/// plants on its soil; each on the drawn ground (the lowest of its corners, so
/// none floats on a slope), left out where the drawn street, a building or the
/// sea holds it.
pub fn item_instances(world: &PropsWorld, clear: &[backs::Clear], out: &mut Vec<GpuPropInstance>) {
    use eo_props::yards::ItemKind;
    use eo_render::props_lib2::{YARD_ITEM_BASE, yard_items as yi};
    let sw = &world.street;
    let sea = eo_water::SEA_LEVEL_Y;
    let blocked = |x: f64, z: f64| sw.buildings.contains(x, z) || sw.paved_at(x, z).is_some() || world.ground(x, z) < sea + 0.3;
    // whether `hit` holds within r of a point (12 headings, every metre out).
    let within = |x: f64, z: f64, r: f64, hit: &dyn Fn(f64, f64) -> bool| {
        (1..=(r.ceil() as i32)).any(|k| {
            let d = (k as f64).min(r);
            (0..12).any(|a| {
                let t = a as f64 * std::f64::consts::TAU / 12.0;
                hit(x + d * t.cos(), z + d * t.sin())
            })
        })
    };
    // a rear yard: a house within 12 m and no drawn street within 6 m (the survey's
    // yards are every lot's open ground: the front setbacks by the walk too).
    let rear = |x: f64, z: f64| within(x, z, 12.0, &|u, v| sw.buildings.contains(u, v)) && !within(x, z, 6.0, &|u, v| sw.paved_at(u, v).is_some());
    // the lowest drawn ground under a footprint (half sizes along the item's own x and z).
    let foot = |x: f64, z: f64, yaw: f64, hx: f64, hz: f64| {
        let (s, c) = yaw.sin_cos();
        [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (0.0, 0.0)]
            .iter()
            .map(|&(a, b)| world.ground(x + a * hx * c + b * hz * s, z - a * hx * s + b * hz * c))
            .fold(f64::MAX, f64::min)
    };
    let push = |out: &mut Vec<GpuPropInstance>, model: u32, x: f64, y: f64, z: f64, yaw: f64, scale: f32, seed: u32| {
        out.push(GpuPropInstance { pos: [x as f32, y as f32, z as f32], yaw: yaw as f32, scale: [scale; 3], model, variant: seed & 255, lamp: 0, slope: 0.0, pad: 0 });
    };
    // a small garden shrub (boxwood or rosemary; a sage now and then) standing on soil at y.
    let plant = |out: &mut Vec<GpuPropInstance>, x: f64, y: f64, z: f64, height: f64, seed: u32| {
        let p = eo_props::yards::YardPlant { kind: eo_props::yards::PlantKind::Bed, x, z, height_m: height, crown_r_m: 0.6 * height, tint: [1.0; 3], seed };
        let Some((model, fh, fr)) = model_for(&p) else { return };
        let u = |k: u32| ((seed.rotate_left(k * 7) >> 8) as f32) / (1u32 << 24) as f32;
        let sy = (height / fh as f64) as f32;
        let sx = ((0.6 * height / fr as f64) as f32).clamp(0.7 * sy, 1.3 * sy);
        let v = 0.85 + 0.3 * u(7);
        out.push(GpuPropInstance {
            pos: [x as f32, (y - 0.04) as f32, z as f32],
            yaw: u(1) * std::f32::consts::TAU,
            scale: [sx, sy, sx],
            model,
            variant: (u(3) * 255.0) as u32,
            lamp: (crate::props::vegetation::pack_tint([v, v, v]) & 0x00ff_ffff) | ((eo_landmarks::vegetation::TIP_NONE as u32) << 24),
            slope: u(3),
            pad: 0,
        });
    };
    for it in eo_props::yards::items() {
        let (x, z, yaw, s) = (it.x, it.z, it.yaw, it.seed);
        if blocked(x, z) || !rear(x, z) || clear.iter().any(|c| c.holds(x, z, 1.0)) {
            continue;
        }
        // (carts stand against a drawn house: within 2 m of one.)
        if it.kind == ItemKind::Carts && !within(x, z, 2.0, &|u, v| sw.buildings.contains(u, v)) {
            continue;
        }
        let u = |k: u32| ((s.rotate_left(k * 5) >> 8) as f64) / (1u32 << 24) as f64;
        match it.kind {
            ItemKind::Carts => {
                // local x along the wall (three.js: x -> (cos yaw, -sin yaw)).
                let (sn, cs) = yaw.sin_cos();
                let n = 2 + (u(1) < 0.7) as usize;
                let order = [[0u32, 1, 2], [1, 0, 2], [0, 2, 1], [2, 1, 0], [1, 2, 0], [2, 0, 1]][(u(2) * 6.0) as usize % 6];
                for k in 0..n {
                    let off = (k as f64 - (n as f64 - 1.0) / 2.0) * 0.62;
                    let (px, pz) = (x + off * cs, z - off * sn);
                    if blocked(px, pz) {
                        continue;
                    }
                    let y = foot(px, pz, yaw, 0.25, 0.3);
                    let jit = (u(3 + k as u32) - 0.5) * 0.25;
                    push(out, YARD_ITEM_BASE + yi::CART + order[k], px, y, pz, yaw + jit, 1.0, s >> (k * 3));
                }
            }
            ItemKind::Patio { wood } => {
                let y = foot(x, z, yaw, 0.9, 0.9);
                push(out, YARD_ITEM_BASE + if wood { yi::PATIO_WOOD } else { yi::PATIO_METAL }, x, y, z, yaw, 1.0, s);
            }
            ItemKind::Grill => {
                let y = foot(x, z, yaw, 0.3, 0.3);
                push(out, YARD_ITEM_BASE + yi::GRILL, x, y, z, yaw, 1.0, s);
            }
            ItemKind::Pot(k) => {
                let scale = (0.75 + 0.5 * u(1)) as f32;
                let r = [0.22, 0.25, 0.33][k as usize] * scale as f64;
                let y = foot(x, z, yaw, r, r);
                push(out, YARD_ITEM_BASE + [yi::POT_TERRACOTTA, yi::POT_GLAZED, yi::BARREL][k as usize], x, y, z, yaw, scale, s);
                let soil = y + yi::SOIL_TOP_M[k as usize] as f64 * scale as f64;
                plant(out, x, soil, z, [0.45, 0.6, 0.8][k as usize] * (0.6 + 0.8 * u(2)), s ^ 0x1234_5678);
            }
            ItemKind::RaisedBed => {
                let y = foot(x, z, yaw, 1.2, 0.6);
                push(out, YARD_ITEM_BASE + yi::RAISED_BED, x, y, z, yaw, 1.0, s);
                // its crop: two rows of small plants along the bed, a few gaps.
                let (sn, cs) = yaw.sin_cos();
                let soil = y + yi::SOIL_TOP_M[3] as f64;
                for row in [-0.28f64, 0.28] {
                    for k in 0..4 {
                        if u(4 + k + (row > 0.0) as u32 * 4) < 0.25 {
                            continue;
                        }
                        // the bed's long side is its local z (2.4 m along the fence's run).
                        let (lx, lz) = (row, -0.85 + k as f64 * 0.57);
                        let (px, pz) = (x + lx * cs + lz * sn, z - lx * sn + lz * cs);
                        plant(out, px, soil, pz, 0.25 + 0.25 * u(12 + k), s.rotate_left(k + 1) ^ 0x0bad_5eed ^ (row > 0.0) as u32);
                    }
                }
            }
            ItemKind::Shed => {
                let y = foot(x, z, yaw, 0.9, 0.6);
                push(out, YARD_ITEM_BASE + yi::SHED, x, y - 0.03, z, yaw, 1.0, s);
            }
        }
    }
}

/// The model a yard plant takes and its height and half crown at scale 1: an
/// ez-tree garden shrub (eo-props `eztree::GARDEN_SHRUBS`: pittosporum,
/// boxwood, rosemary) or one of the coastal shrubs (coyote brush, sage) for
/// variety; the lawn's turf patch. Tall shrubs are mostly pittosporum, middling
/// ones boxwood and pittosporum, the beds rosemary, boxwood balls and sage.
fn model_for(p: &eo_props::yards::YardPlant) -> Option<(u32, f32, f32)> {
    use eo_props::yards::PlantKind;
    use eo_render::props_lib2::vegetation_models as vm;
    let r = (p.seed >> 8) % 100;
    let ez = |model: u32, id: &str| eo_props::eztree::ez_species(id).ok().map(|s| (model, s.height_m as f32, s.max_half_crown_m as f32));
    let garden = |i: usize| ez(vm::V_GARDEN + i as u32, eo_props::eztree::GARDEN_SHRUBS[i]);
    let coastal = |i: usize| ez(vm::V_SHRUB + i as u32, eo_props::eztree::COASTAL_SHRUBS[i]);
    match p.kind {
        PlantKind::Lawn => Some((vm::V_LAWN, 0.08, 0.7)),
        // a bed's weeds: a quarter rough turf (the lawn's blades, taller: a dense
        // mesh, so the fewest), the rest the headlands' short tufts and taller wild
        // grass bunches (crossed cards, a tenth of the turf's triangles).
        PlantKind::Weeds => Some(match r {
            0..=24 => (vm::V_LAWN, 0.08, 0.7),
            25..=79 => (vm::V_TUFT, 0.3, 0.45),
            _ => (vm::V_GRASS, 0.65, 0.65),
        }),
        PlantKind::Tree => tree_model(p.height_m, p.crown_r_m, p.seed),
        PlantKind::Bed => match r {
            0..=39 => garden(2),
            40..=74 => garden(1),
            _ => coastal(1),
        },
        // (a tall one is as often a big shrub pruned up into a small tree, a bay, a
        // ceanothus or a loquat, as a screen leafy to the ground: the dense
        // evergreen's crown on a short trunk, so a garden's tall shrubs are not one shape.)
        _ if p.height_m >= 2.2 => match r {
            0..=44 => garden(0),
            45..=64 => coastal(0),
            _ => ez(vm::V_GARDEN_TREE + 1, eo_props::eztree::GARDEN_TREES[1]),
        },
        _ if p.height_m >= 1.8 => match r {
            0..=64 => garden(0),
            _ => coastal(0),
        },
        _ => match r {
            0..=44 => garden(1),
            45..=74 => garden(0),
            _ => coastal(0),
        },
    }
}

/// A yard tree's drawn crown over its measured radius (the lidar survey's area-equivalent
/// radius of the crown's segment, which the leaves' tips reach past; INFERRED).
const TREE_CROWN_REACH: f64 = 1.2;

/// A yard tree's model (eo-props `eztree::GARDEN_TREES`) and its height and half
/// crown at scale 1: a conifer where the crown is narrow for its height (a
/// half crown under a fifth of it, a cypress's or juniper's; the measured
/// yards' median is 0.29), else a broadleaf or
/// a dense evergreen by the tree's hash (a quarter of the broadleaves grey:
/// olive, acacia, `tree_tint`).
fn tree_model(height_m: f64, crown_r_m: f64, seed: u32) -> Option<(u32, f32, f32)> {
    use eo_render::props_lib2::vegetation_models as vm;
    let r = (seed >> 8) % 100;
    let i = if crown_r_m < 0.2 * height_m {
        2
    } else if r < 55 {
        0
    } else {
        1
    };
    let s = eo_props::eztree::ez_species(eo_props::eztree::GARDEN_TREES[i]).ok()?;
    Some((vm::V_GARDEN_TREE + i as u32, s.height_m as f32, s.max_half_crown_m as f32))
}

/// The yards' shrubs, bed plants and lawn turf (eo-props yards.rs `plants`)
/// as the garden and coastal ez-tree shrubs and the lawn patch (`model_for`),
/// each at its measured height and crown, tinted by the aerial's colour over
/// it (half way to it: the aerial is greyed by haze and blur; a lawn patch
/// mottled round that), sheared onto the drawn ground; left out where the
/// drawn street, a drawn building or the sea holds it.
pub fn plant_instances(world: &PropsWorld, clear: &[backs::Clear], out: &mut Vec<GpuPropInstance>) {
    use eo_props::yards::PlantKind;
    let sw = &world.street;
    let sea = eo_water::SEA_LEVEL_Y;
    // the measured trees standing in the yards join the canopy's (the yards draw them, not the street trees' rings).
    let measured: Vec<eo_props::yards::YardPlant> = eo_props::lidar_trees::all()
        .iter()
        .enumerate()
        .filter(|(_, t)| eo_props::yards::in_yard(t.x, t.z))
        .map(|(i, t)| eo_props::yards::YardPlant { kind: PlantKind::Tree, x: t.x, z: t.z, height_m: t.height_m, crown_r_m: t.crown_r_m, tint: [1.0; 3], seed: (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995 })
        .collect();
    let mut trees = 0;
    for p in eo_props::yards::plants().iter().chain(measured.iter()) {
        // (the lawn's turf: its tint the aerial's, nearer the measured one than a shrub's.)
        let (x, z) = (p.x, p.z);
        if sw.buildings.contains(x, z) || sw.paved_at(x, z).is_some() || world.ground(x, z) < sea + 0.3 {
            continue;
        }
        let Some((model, fh, fr)) = model_for(p) else { continue };
        // (a back stair's footprint: no shrub, tree or grass bunch grows through it; the lawn under it stays.)
        // (a shrub by it: its crown would grow through the landings.)
        let pad = match p.kind {
            PlantKind::Tree => 0.6,
            PlantKind::Shrub => 0.3 + p.crown_r_m.min(1.2),
            _ => 0.4,
        };
        if p.kind != PlantKind::Lawn && clear.iter().any(|c| c.holds(x, z, pad)) {
            continue;
        }
        let weeds = p.kind == PlantKind::Weeds;
        let lawn = p.kind == PlantKind::Lawn || weeds;
        // (a weed drawn as a grass bunch or flowers rather than turf: its own blades' tint.)
        let bunch = weeds && model != eo_render::props_lib2::vegetation_models::V_LAWN;
        let tree = p.kind == PlantKind::Tree;
        trees += tree as usize;
        // (a bunch stands taller than the turf's tufts: 1.3 x a tuft, 2.4 x the grass.)
        let stand = if !bunch {
            1.0
        } else if model == eo_render::props_lib2::vegetation_models::V_TUFT {
            1.3
        } else {
            2.4
        };
        let sy = (stand * p.height_m / fh as f64) as f32;
        // (a tree's crown is drawn a fifth wider than measured: the survey's radius is its
        // segment's area-equivalent, inside the leaves' reach.)
        let crown = p.crown_r_m * if tree { TREE_CROWN_REACH } else { 1.0 };
        let sx = if lawn { 1.0 } else { ((crown / fr as f64) as f32).clamp(if tree { 0.6 } else { 0.7 } * sy, if tree { 1.6 } else { 1.5 } * sy) };
        // a lawn's mowing height varies a little patch to patch.
        let sy = if weeds { sy } else if lawn { 0.85 + 0.3 * ((p.seed >> 4) & 255) as f32 / 255.0 } else { sy };
        // (a weed tuft is its own width: the patch's 0.7 m radius scaled to it.)
        // (a bunch's cards are sparser than the turf's blades: drawn wider, so a drift reads as cover.)
        let sx = if weeds { (p.crown_r_m / fr as f64 * if bunch { 1.9 } else { 1.0 }) as f32 } else { sx };
        let u = |k: u32| ((p.seed.rotate_left(k * 7) >> 8) as f32) / (1u32 << 24) as f32;
        // the aerial's colour half way; a lawn patch its own value and hue round it
        // (the turf's mottle a patch across: water, wear and the mower).
        let mut tint = p.tint.map(|t| 1.0 + 0.5 * (t - 1.0));
        // a grey-leaved tree (olive, acacia): a quarter of the broadleaves, greyed and lighter.
        if tree && model == eo_render::props_lib2::vegetation_models::V_GARDEN_TREE && (p.seed >> 8) % 100 < 14 {
            tint = [tint[0] * 1.35, tint[1] * 1.15, tint[2] * 1.5];
        }
        if !lawn && !tree {
            // a garden's shrubs are not one green: each its own value and cast, and some
            // the cultivars' colours: a fifth yellow-green (golden privet, euonymus), a
            // tenth blue-grey (lavender, westringia, senecio), one in twenty bronze
            // (purple pittosporum, phormium, loropetalum) (INFERRED from the city's
            // garden plantings; the leaf shading halves a cast's chroma with `--crown-light`).
            let (v, h, c) = (0.78 + 0.44 * u(7), u(8) - 0.5, u(9));
            tint = [tint[0] * v * (1.0 + 0.35 * h), tint[1] * v, tint[2] * v * (1.0 - 0.35 * h)];
            let cast = if c < 0.2 {
                [1.35, 1.18, 0.7]
            } else if c < 0.3 {
                [1.2, 1.12, 1.55]
            } else if c < 0.35 {
                [1.6, 0.72, 0.95]
            } else {
                [1.0; 3]
            };
            tint = [tint[0] * cast[0], tint[1] * cast[1], tint[2] * cast[2]];
        }
        if lawn {
            let (v, h) = (0.9 + 0.2 * u(5), u(6) - 0.5);
            tint = [tint[0] * v * (1.0 + 0.25 * h), tint[1] * v, tint[2] * v * (1.0 - 0.25 * h)];
        }
        // the shaded beds' weeds: darker, a little yellower than the turf.
        if weeds && !bunch {
            tint = [tint[0] * 0.85, tint[1] * 0.78, tint[2] * 0.6];
        }
        if bunch {
            // the season's grass (the headlands' green and cured albedos), a clump its own value.
            // (blue raised to 0.45 of green, as the lawn's `LAWN_LIVE`: the headlands' grass
            // albedo's 0.34 drew a lime under the play look's camera.)
            let g = crate::props::vegetation::season_grass(x, z);
            let v = 0.75 + 0.4 * u(5);
            tint = [g[0] * v * 1.05, g[1] * v, (g[2] * 0.9).max(0.45 * g[1]) * v];
        }
        let d = 0.5;
        let grad = [((world.ground(x + d, z) - world.ground(x - d, z)) / (2.0 * d)) as f32, ((world.ground(x, z + d) - world.ground(x, z - d)) / (2.0 * d)) as f32];
        out.push(GpuPropInstance {
            pos: [x as f32, (world.ground(x, z) - if lawn { eo_landmarks::vegetation::GRASS_SINK_M } else if tree { 0.08 } else { 0.12 }) as f32, z as f32],
            yaw: u(1) * std::f32::consts::TAU,
            // (a weed tuft is an oval, up to twice as long as wide.)
            scale: [sx, sy, sx * if weeds { 0.5 + 1.0 * u(2) } else { 0.85 + 0.3 * u(2) }],
            model,
            // (the yard reach is the shrubs': a tree is drawn and casts as the coastal trees
            // do, a bed's plant and the lawn's turf at their own reach.)
            variant: (u(3) * 255.0) as u32 | if p.kind == PlantKind::Shrub { eo_render::props_lib2::vegetation_models::YARD_PLANT_BIT } else { 0 },
            lamp: (crate::props::vegetation::pack_tint(tint) & 0x00ff_ffff) | ((eo_landmarks::vegetation::TIP_NONE as u32) << 24),
            slope: u(3),
            pad: crate::props::vegetation::pack_grad(if tree { [0.0; 2] } else { grad }),
        });
    }
    if trees > 0 {
        eprintln!("yards: {trees} trees drawn as the garden species ({} of them measured)", measured.len());
    }
}

/// A wood fence's framing, as pieces of the fence's own box (eo-render
/// props_yards.wgsl draws them as plain timber, `TIMBER_BIT`): a 4x4 post
/// (dressed 3-1/2 in) at the piece's start, and at its end where the fence
/// stops; two 2x4 rails (3-1/2 x 1-1/2 in dressed) on the framing side, 0.35 m
/// over the ground and 0.3 m under the top, following the grade; a 2x6 cap
/// laid flat on top (dressed sizes: American Softwood Lumber Standard, NIST
/// PS 20; the layout is a common board-on-rail privacy fence, INFERRED).
#[allow(clippy::too_many_arguments)]
fn timber(out: &mut Vec<GpuPropInstance>, p: &eo_props::yards::FencePiece, line: u32, side: f64, last: bool, lean: f64, capped: bool) {
    const IN: f64 = 0.0254;
    let t = eo_props::yards::THICKNESS_M;
    let (sy, cy) = p.yaw.sin_cos();
    let along = [sy, cy];
    let across = [cy, -sy];
    let foot = p.pos[1];
    let top = foot + p.height;
    let at = |s: f64, x: f64| [p.pos[0] + along[0] * s + across[0] * x, p.pos[2] + along[1] * s + across[1] * x];
    let mut push = |c: [f64; 2], y: f64, scale: [f64; 3], slope: f64, pad: u32| {
        out.push(GpuPropInstance {
            pos: [c[0] as f32, y as f32, c[1] as f32],
            yaw: p.yaw as f32,
            scale: scale.map(|v| v as f32),
            model: lib2::YARD_FENCE,
            variant: line | TIMBER_BIT,
            lamp: 0,
            slope: slope as f32,
            pad,
        });
    };
    let post = 3.5 * IN;
    let rail = (1.5 * IN, 3.5 * IN);
    let off = side * (0.5 * t + 0.5 * post);
    let half = 0.5 * p.length;
    for (s, here) in [(-half, true), (half, last)] {
        if here {
            let y = foot + p.slope * s;
            // (a post shears with its boards)
            push(at(s, off), y, [post, top - foot + 0.06, post], 0.0, pack_lean(lean));
        }
    }
    let roff = side * (0.5 * t + 0.5 * rail.0);
    for h in [0.35 + eo_props::yards::SINK_M, p.height - 0.3] {
        // (a level framing piece is only moved over by the lean at its height)
        push(at(0.0, roff + lean * h), foot + h - 0.5 * rail.1, [rail.0, rail.1, p.length], p.slope, 0);
    }
    if capped {
        push(at(0.0, side * 0.5 * (post - t).max(0.0) * 0.5 + lean * p.height), top, [5.5 * IN, 1.5 * IN, p.length], p.slope, 0);
    }
}

/// The fence pieces' `variant` bit for its framing (posts, rails, the cap): plain timber.
pub const TIMBER_BIT: u32 = 1 << 30;

/// (`--wall-condition`) An aged span's boards (a darker foot), and a board
/// replaced in fresher wood (props_yards.wgsl `PR_FENCE_OLD`, `PR_FENCE_FRESH`).
pub const OLD_BIT: u32 = 1 << 28;
pub const FRESH_BIT: u32 = 1 << 29;

/// The fences' block of the arena: waiting for the props renderer, then (at, n).
#[derive(Default)]
pub struct FenceBlock {
    pub pending: Vec<GpuPropInstance>,
    pub block: (u32, u32),
    /// The plan fences' revision the block holds (`plan_update`).
    pub seen: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
    use glam::DVec3;

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }

    /// (`--solid-traffic`) A fence across the way, cut into the pieces that are drawn: a walker
    /// and a car come to rest at it, and pass where there is none.
    #[test]
    fn a_yard_fence_stops_a_walker_and_a_car() {
        // Over the seam between two collision tiles (z = 0 is one), at an angle to them.
        let fence = eo_props::yards::Fence { a: [-9.0, 11.0], b: [9.0, 13.0], height_m: 1.8 };
        let mut solids = FenceSolids::default();
        for p in eo_props::yards::pieces(&fence, &|_, _| 0.0, &|_, _| false) {
            solids.push(&p, &board_runs(&p, None), 0.0);
        }
        assert!(solids.0.len() == 2 && solids.0.values().map(Vec::len).sum::<usize>() >= 9);
        let solids = Arc::new(solids);
        let run = |fenced: bool, drive: bool| {
            let sources: Vec<Arc<dyn SolidSource>> = if fenced { vec![solids.clone()] } else { vec![] };
            let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty().with_solids(sources)), 1);
            world.load_blocking(DVec3::ZERO, 60.0);
            let mut player = Player::new(DVec3::ZERO, 0.0);
            if drive {
                let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
                player.enter_vehicle(car);
                world.physics.bodies[player.vehicles[car].body].set_linvel([0.0, 0.0, 14.0].into(), true);
            }
            for _ in 0..if drive { 120 } else { 600 } {
                player.fixed_step(&mut world, &StepInput { move_y: 1.0, ..Default::default() });
            }
            player.position(&world).z
        };
        let (walk, walk_stopped) = (run(false, false), run(true, false));
        let (drive, drive_stopped) = (run(false, true), run(true, true));
        println!("walker {walk:.2} m without, {walk_stopped:.2} m with; car {drive:.2} m without, {drive_stopped:.2} m with (fence at 12 m)");
        assert!(walk > 13.0 && (11.0..11.8).contains(&walk_stopped));
        assert!(drive > 16.0 && drive_stopped < 10.5);
    }

    #[test]
    fn a_plan_fence_stands_on_its_line_and_the_ground_and_a_shared_one_is_drawn_once() {
        let ground = |x: f64, z: f64| 0.1 * x - 0.05 * z;
        let line = |a, b| PlanLine { fence: Fence { a, b, height_m: 1.8 }, rails_in: false, age: Some(0.0), inside: [3.0, 4.0] };
        let lines = [line([0.0, 0.0], [0.0, 9.0]), line([0.0, 9.0], [7.0, 9.0])];
        let spans = plan_spans(&lines, &ground, &|_, _| false, &[], false);
        assert_eq!(spans.len(), 2);
        for (span, l) in spans.iter().zip(&lines) {
            assert!((span.pieces.iter().map(|p| p.length).sum::<f64>() - if l.fence.a[0] == l.fence.b[0] { 9.0 } else { 7.0 }).abs() < 1e-9);
            for p in &span.pieces {
                assert!(beside(p.pos[0], p.pos[2], l.fence.a, l.fence.b));
                let (s, c) = p.yaw.sin_cos();
                for end in [-0.5, 0.5] {
                    let d = end * p.length;
                    let foot = p.pos[1] + p.slope * d;
                    assert!((foot - (ground(p.pos[0] + s * d, p.pos[2] + c * d) - eo_props::yards::SINK_M)).abs() < 1e-9, "on the ground");
                }
                // the rails face away from the yard: local +X (cos, -sin) away from `inside`
                assert!(span.side * ((3.0 - p.pos[0]) * c - (4.0 - p.pos[2]) * s) < 0.0);
            }
        }
        let mut one = vec![];
        let mut houses = BTreeMap::from([("a".to_string(), spans)]);
        draw_plan(&houses, &mut one);
        // the neighbour's side fence is this house's left one, a little off
        let next = [line([0.1, 0.0], [0.1, 9.0])];
        houses.insert("b".into(), plan_spans(&next, &ground, &|_, _| false, &[], false));
        let mut two = vec![];
        draw_plan(&houses, &mut two);
        assert_eq!(one.len(), two.len());
        // a measured fence on the line takes the plan's place
        let measured = [lines[0].fence];
        let left = plan_spans(&lines[..1], &ground, &|_, _| false, &measured, false);
        assert!(left[0].pieces.is_empty());
    }
}
