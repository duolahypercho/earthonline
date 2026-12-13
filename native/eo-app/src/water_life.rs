//! Day visitors on the dry side of a mapped shore. The locations stay in world
//! space when the camera moves. Only a local window of the existing shore
//! fields, walkable triangles and rigged people is needed.
use crate::dolores_visitors::{casual_pool, make_visitor};
use eo_agents::feed::{Decks, Ground, person_held_phone_instance};
use eo_agents::{GpuAgent, library::Library, motion::Family};
use eo_sim::rng::{hash_string, keyed_random};
use glam::{DVec2, Quat};
use std::sync::Arc;

const CELL: f64 = 16.0;
const VIEW: f64 = 90.0;
const SEARCH: f64 = 36.0;

// Sample a metre at a time along the local shoreline tangent. A visitor slows
// down to watch the surf at each end of the walk, then goes back the other way.
const SPAN: usize = 16;
const HALF: f64 = SPAN as f64 / 2.0;
const RAMP: f64 = 0.8;

struct Stroll {
    height: [f64; SPAN + 1],
    pace: f64,
    pause: f64,
    offset: f64,
    priority: f64,
    style: usize,
}

struct Step {
    along: f64,
    y: f64,
    turn: f64,
    speed: f64,
    odometer: f64,
}

impl Stroll {
    fn on_sand(
        pos: DVec2,
        normal: DVec2,
        key: &str,
        floor: &impl Fn(DVec2) -> Option<f64>,
    ) -> Option<Self> {
        let mut height = [0.0; SPAN + 1];
        for i in 0..=SPAN {
            let q = pos + normal.perp() * (i as f64 - HALF);
            let y = floor(q)?;
            if i > 0 && (y - height[i - 1]).abs() > 0.12 {
                return None;
            }
            for side in [-0.35, 0.35] {
                if (floor(q + side * normal)? - y).abs() > 0.055 {
                    return None;
                }
            }
            height[i] = y;
        }
        Some(Self {
            height,
            pace: 0.92 + keyed_random(key, "pace") * 0.53,
            pause: 3.0 + keyed_random(key, "pause") * 8.0,
            offset: keyed_random(key, "offset"),
            priority: keyed_random(key, "stroll"),
            style: 0,
        })
    }

    // Distance, heading and gait share the simulation pose time. Integrating
    // speed analytically preserves the same footfall on a seek or a cut.
    fn at(&self, time: f64) -> Step {
        let travel = SPAN as f64 / self.pace + RAMP;
        let leg = travel + self.pause;
        let clock = time + 2.0 * leg * self.offset;
        let count = (clock / leg).floor();
        let sign = if count.rem_euclid(2.0) == 0.0 {
            1.0
        } else {
            -1.0
        };
        let t = clock.rem_euclid(leg);
        let left = (travel - t).max(0.0);
        let ramp = |u: f64| self.pace * u * u / (2.0 * RAMP);
        let distance = if t < RAMP {
            ramp(t)
        } else if left < RAMP {
            SPAN as f64 - ramp(left)
        } else {
            self.pace * (t - RAMP * 0.5)
        };
        let smooth = |u: f64| {
            let a = u.clamp(0.0, 1.0);
            a * a * (3.0 - 2.0 * a)
        };
        let along = sign * (distance - HALF);
        let u = (along + HALF).clamp(0.0, SPAN as f64);
        let j = (u as usize).min(SPAN - 1);
        Step {
            along,
            y: self.height[j] + (u - j as f64) * (self.height[j + 1] - self.height[j]),
            turn: sign * std::f64::consts::FRAC_PI_2 * (smooth(t - travel) - smooth(leg - t)),
            speed: self.pace * (t.min(left) / RAMP).min(1.0),
            odometer: count * SPAN as f64 + distance,
        }
    }
}

struct Visitor {
    pos: DVec2,
    y: f64,
    yaw: f32,
    key: String,
    slot: usize,
    family: Family,
    phase: f64,
    arrival: f64,
    stroll: Option<Box<Stroll>>,
}

pub(crate) struct WaterLife {
    coast: Option<Arc<eo_water::WaterData>>,
    inland: Option<Arc<eo_landmarks::InlandWater>>,
    park: Option<Arc<crate::park::Preview>>,
    centre: Option<(i32, i32)>,
    near: Vec<Visitor>,
    pool: Vec<(usize, u32)>,
    drawn: Vec<(&'static str, [f32; 3])>,
}

// The dry side of every field is negative. A central difference of the
// distance points *towards* the view, including on the shores of islands.
fn facing(p: DVec2, sdf: &impl Fn(DVec2) -> Option<f64>) -> Option<DVec2> {
    let gradient = |axis| Some(sdf(p + axis)? - sdf(p - axis)?);
    DVec2::new(gradient(DVec2::X)?, gradient(DVec2::Y)?).try_normalize()
}

fn anchor(i: i32, j: i32) -> (String, DVec2) {
    let key = format!("shore-{i}-{j}");
    let offset = |axis| 0.13 + 0.74 * keyed_random(&key, axis);
    let p = DVec2::new(i as f64 + offset("x"), j as f64 + offset("z")) * CELL;
    (key, p)
}

// Both feet need a solid, nearly level surface. This rejects the rim of
// decks, the gaps in clipped paths and the sides of a dune.
fn footing(p: DVec2, floor: &impl Fn(DVec2) -> Option<f64>) -> Option<f64> {
    let y = floor(p)?;
    for side in [DVec2::X, DVec2::Y, -DVec2::X, -DVec2::Y] {
        if (floor(p + 0.35 * side)? - y).abs() > 0.055 {
            return None;
        }
    }
    Some(y)
}

impl WaterLife {
    pub fn new(world: &crate::World) -> Self {
        Self {
            coast: world.water.clone(),
            inland: world.inland_water.clone(),
            park: world.park.clone(),
            centre: None,
            near: vec![],
            pool: vec![],
            drawn: vec![],
        }
    }

    pub fn visitors(&self) -> &[(&'static str, [f32; 3])] {
        &self.drawn
    }

    // Keep only the local neighbours needed by this pump. The margin around
    // the ring covers the whole focus cell, so crossing a cell cannot move a group.
    pub fn prepare(
        &mut self,
        lib: Option<&Library>,
        ground: &Ground,
        decks: Option<&Decks>,
        focus: [f64; 3],
        hour: f64,
    ) -> bool {
        self.drawn.clear();
        let Some(lib) = lib.filter(|l| !l.meta.people_models.is_empty()) else {
            return false;
        };
        if !(5.5..20.5).contains(&hour) {
            return false;
        }
        if self.pool.is_empty() {
            self.pool = casual_pool(lib);
            if self.pool.is_empty() {
                return false;
            }
        }
        let centre = (
            (focus[0] / CELL).floor() as i32,
            (focus[1] / CELL).floor() as i32,
        );
        if self.centre != Some(centre) {
            self.centre = Some(centre);
            self.near.clear();
            // Include conflicting walks beyond the draw radius so a camera
            // cell change cannot decide which of two nearby walkers survives.
            let reach = ((VIEW + 3.0 * HALF + 2.0) / CELL).ceil() as i32;
            for i in centre.0 - reach..=centre.0 + reach {
                for j in centre.1 - reach..=centre.1 + reach {
                    let (key, p) = anchor(i, j);
                    self.place(p, key, ground, decks);
                }
            }
            // Two swept strips must not meet even if both people turn at
            // the closest ends. Compete only against fixed world-space keys.
            let paths: Vec<_> = self
                .near
                .iter()
                .filter_map(|v| v.stroll.as_ref().map(|s| (v.pos, s.priority)))
                .collect();
            self.near.retain_mut(|v| {
                let Some(s) = v.stroll.as_mut() else {
                    return true;
                };
                if paths.iter().any(|&(p, priority)| {
                    priority < s.priority && v.pos.distance_squared(p) < (2.0 * HALF + 1.6).powi(2)
                }) {
                    return false;
                }
                let (pool, _) = self.pool[v.slot % self.pool.len()];
                s.style = lib.meta.motion.pick_style(
                    pool,
                    s.pace,
                    lib.meta.person_scale(pool) as f32,
                    false,
                    &v.key,
                );
                true
            });
        }
        !self.near.is_empty()
    }

    fn place(&mut self, p: DVec2, key: String, ground: &Ground, decks: Option<&Decks>) {
        let lake = |q: DVec2| {
            self.park
                .as_ref()
                .and_then(|park| park.lake_bank_sdf_at(q.x, q.y, SEARCH))
                .or_else(|| {
                    self.inland
                        .as_ref()
                        .and_then(|w| w.inland_bank_sdf_at(q.x, q.y, SEARCH))
                })
                .map(|(_, s)| f64::from(s))
        };
        let sea = |q: DVec2| self.coast.as_ref().map(|w| w.field.signed_at(q.x, q.y));
        let inland = lake(p);
        let Some(d) = inland.or_else(|| sea(p)) else {
            return;
        };
        if !(-32.0..-1.6).contains(&d) {
            return;
        }
        let sand = |q: DVec2| {
            self.coast
                .as_ref()
                .is_some_and(|w| w.field.beach_at(q.x, q.y) > 0.85)
        };
        let beach = inland.is_none() && sand(p);
        if !beach && d < -16.0 {
            return;
        }
        // Keep the walking strip clear of stationary groups. The shoulder
        // samples of each route must be on exposed sand as well.
        let moving = beach && d >= -18.5;
        if beach && !moving && (d > -21.0 || keyed_random(&key, "attend") > 0.67) {
            return;
        }
        let floor = |q: DVec2| {
            if let Ground::Street(street) = ground
                && street.on_other_carriageway(q.x, q.y, usize::MAX)
            {
                return None;
            }
            if beach {
                let dry = -sea(q)?;
                if !sand(q) || dry < 7.0 || (moving && dry > 18.5) || (!moving && dry < 20.5) {
                    return None;
                }
                let y = match ground {
                    // The street carpet already includes the shore press.
                    Ground::Street(street) => street.carpet_y(q.x, q.y),
                    _ => self
                        .coast
                        .as_ref()?
                        .field
                        .press_ground(q.x, q.y, ground.y(q.x, q.y)),
                };
                return (y > eo_water::SEA_LEVEL_Y + 0.2).then_some(y);
            }
            self.park
                .as_ref()
                .and_then(|park| park.trail_y(q.x, q.y))
                .or_else(|| decks?.top(q.x, q.y))
        };
        let Some(y) = footing(p, &floor) else { return };
        let Some(towards) = (if inland.is_some() {
            facing(p, &lake)
        } else {
            facing(p, &sea)
        }) else {
            return;
        };
        let side = towards.perp();
        let spacing = (1.0 + 0.32 * keyed_random(&key, "spacing")) * eo_data::groundscale::people();
        let next = p + side * spacing;
        let choice = keyed_random(&key, "activity");
        let arrival = keyed_random(&key, "arrival");
        let slot = hash_string(&key) as usize;
        let mut add = |pos: DVec2,
                       y: f64,
                       dir: DVec2,
                       family: Family,
                       member: usize,
                       stroll: Option<Stroll>| {
            let key = format!("{key}-{member}");
            self.near.push(Visitor {
                pos,
                y,
                yaw: dir.x.atan2(dir.y) as f32,
                phase: keyed_random(&key, "phase"),
                key,
                slot: slot.wrapping_add(member),
                family,
                arrival,
                stroll: stroll.map(Box::new),
            });
        };
        if moving {
            if let Some(stroll) = Stroll::on_sand(p, towards, &key, &floor) {
                add(p, y, towards, Family::Idle, 0, Some(stroll));
            }
        } else if choice < (if beach { 0.30 } else { 0.46 })
            && let Some(other_y) = footing(next, &floor).filter(|v| (v - y).abs() < 0.15)
        {
            let stance = |role| 0.12 + keyed_random(&key, role) * 0.57;
            add(
                p,
                y,
                side + towards * stance("speaker"),
                Family::Talk,
                0,
                None,
            );
            add(
                next,
                other_y,
                -side + towards * stance("partner"),
                Family::Listen,
                1,
                None,
            );
        } else if choice > 0.82 {
            // The library's Photo motion is a selfie, with the view behind the subject.
            add(p, y, -towards, Family::Photo, 0, None);
        } else {
            add(
                p,
                y,
                towards + side * (choice - 0.5) * 0.5,
                Family::Idle,
                0,
                None,
            );
        }
    }

    pub fn append(
        &mut self,
        lib: &Library,
        focus: [f64; 3],
        time: f64,
        hour: f64,
        out: &mut Vec<GpuAgent>,
    ) {
        let centre = DVec2::new(focus[0], focus[1]);
        let attendance = ((hour - 5.5).min(20.5 - hour) / 2.5).clamp(0.0, 1.0);
        for v in &self.near {
            if v.arrival > attendance {
                continue;
            }
            let motion = v.stroll.as_deref().map(|path| (path, path.at(time)));
            let (position, y, heading) = match &motion {
                None => (v.pos, v.y, v.yaw),
                Some((_, step)) => {
                    let side = DVec2::new(-(v.yaw as f64).cos(), (v.yaw as f64).sin());
                    (v.pos + side * step.along, step.y, v.yaw + step.turn as f32)
                }
            };
            if position.distance_squared(centre) > VIEW * VIEW {
                continue;
            }

            let (pool_idx, model) = self.pool[v.slot % self.pool.len()];
            let pose = |family: Family, yaw: f32| {
                let mut person = make_visitor(
                    lib,
                    pool_idx,
                    model,
                    position.x,
                    y,
                    position.y,
                    Quat::from_rotation_y(yaw).to_array(),
                    family,
                    0.0,
                    &v.key,
                    time,
                    v.phase,
                    1.0,
                );
                if let Some(g) = lib.generator {
                    person.color = g.park(v.slot)
                }
                person
            };
            let mut person = pose(v.family, heading);
            let action = if let Some((path, step)) = motion {
                let motion = &lib.meta.motion;
                let stride = (motion.walk_of(pool_idx, path.style)[0] * person.scale).max(0.35);
                person.anim =
                    motion.walk_anim(path.style, step.odometer / f64::from(stride) + v.phase);
                person.speed = step.speed as f32;
                if step.speed > 0.0 {
                    "walking"
                } else {
                    "watching"
                }
            } else {
                match v.family {
                    Family::Photo => {
                        if lib.has_motion_family(Family::Photo)
                            && let Some(phone) =
                                person_held_phone_instance(lib, &person, Family::Photo)
                        {
                            out.push(phone);
                            "selfie"
                        } else {
                            person = pose(Family::Idle, v.yaw + std::f32::consts::PI);
                            "watching"
                        }
                    }
                    Family::Talk => "talking",
                    Family::Listen => "listening",
                    _ => "watching",
                }
            };
            self.drawn.push((action, person.pos));
            out.push(person);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_water::field::{ShoreField, to_half_three};

    fn coast() -> WaterLife {
        // Synthetic straight sea, positive X wet, with no bake or city dependencies.
        let field = ShoreField {
            origin: [-32.0, -32.0],
            size: [64.0, 64.0],
            width: 2,
            height: 2,
            half: [-32.0, 0.0, 32.0, 0.0, -32.0, 0.0, 32.0, 0.0]
                .map(to_half_three)
                .to_vec(),
            range: [-32.0, 32.0],
            beach_texels: 0,
            bake_ms: 0.0,
        };
        WaterLife {
            coast: Some(Arc::new(eo_water::WaterData {
                field,
                field_from_cache: false,
                ms: 0.0,
            })),
            inland: None,
            park: None,
            centre: None,
            near: vec![],
            pool: vec![],
            drawn: vec![],
        }
    }
    #[test]
    fn water_life_only_uses_dry_supported_views() {
        let mut life = coast();
        let deck = Decks::new(vec![
            [[-12., 2., -6.], [8., 2., -6.], [8., 2., 6.]],
            [[-12., 2., -6.], [8., 2., 6.], [-12., 2., 6.]],
        ]);
        let p = DVec2::new(-5.0, 0.0);
        let key = (0..100)
            .map(|i| anchor(i, 0).0)
            .find(|k| (0.5..0.8).contains(&keyed_random(k, "activity")))
            .unwrap();
        for q in [
            DVec2::new(4.0, 0.0),
            DVec2::new(-0.5, 0.0),
            DVec2::new(-5.0, 5.85),
        ] {
            life.place(q, key.clone(), &Ground::Flat, Some(&deck));
        }
        life.place(p, key.clone(), &Ground::Flat, None);
        assert!(
            life.near.is_empty(),
            "open water, bank lip, edge of a deck, or no deck"
        );
        life.place(p, key, &Ground::Flat, Some(&deck));
        assert_eq!(life.near.len(), 1);
        assert_eq!(life.near[0].y, 2.0);
        assert!(life.near[0].yaw.sin() > 0.97, "a viewer faces the sea");
    }

    #[test]
    fn water_life_conversations_require_a_partner_with_footing() {
        let mut life = coast();
        let deck = Decks::new(vec![
            [[-12., 1., -6.], [-1., 1., -6.], [-1., 1., 6.]],
            [[-12., 1., -6.], [-1., 1., 6.], [-12., 1., 6.]],
        ]);
        let key = (0..100)
            .map(|i| anchor(i, 0).0)
            .find(|k| keyed_random(k, "activity") < 0.46)
            .unwrap();
        life.place(
            DVec2::new(-5.0, 0.0),
            key.clone(),
            &Ground::Flat,
            Some(&deck),
        );
        assert_eq!(life.near.len(), 2);
        let [a, b] = &life.near[..] else {
            unreachable!()
        };
        assert!(matches!(
            (a.family, b.family),
            (Family::Talk, Family::Listen)
        ));
        assert!(a.yaw.cos() > 0.8 && b.yaw.cos() < -0.8);
        assert_eq!(a.arrival, b.arrival);
        assert_ne!(a.slot, b.slot);
        assert_ne!(a.phase, b.phase);
        life.near.clear();
        life.place(DVec2::new(-5.0, 5.5), key, &Ground::Flat, Some(&deck));
        assert_eq!(life.near.len(), 1);
        assert!(matches!(life.near[0].family, Family::Idle));
    }

    #[test]
    fn water_life_walk_follows_the_ground_and_turns_only_at_rest() {
        let mut walk =
            Stroll::on_sand(DVec2::ZERO, DVec2::X, "walk", &|p| Some(1.0 + p.y * 0.03)).unwrap();
        walk.offset = 0.0;
        walk.pace = 1.2;
        let travel = SPAN as f64 / walk.pace + RAMP;
        let leg = travel + walk.pause;
        let a = walk.at(2.0);
        let b = walk.at(3.0);
        assert!((b.along - a.along - walk.pace).abs() < 1e-10);
        assert!((b.y - (1.0 + b.along * 0.03)).abs() < 1e-10);
        let rest = walk.at(travel + walk.pause * 0.5);
        assert_eq!(rest.speed, 0.0);
        assert_eq!(rest.turn, 0.0);
        assert_eq!(rest.along, HALF);
        let departing = walk.at(leg + 3.0);
        assert_eq!(b.turn, -departing.turn);
        assert!((b.along + departing.along).abs() < 1e-10);
        assert!((departing.odometer - b.odometer - SPAN as f64).abs() < 1e-10);
        let before = walk.at(leg - 1e-4);
        let after = walk.at(leg + 1e-4);
        assert!((before.turn - after.turn).abs() < 1e-6);
        assert!((before.along - after.along).abs() < 1e-6);
    }

    #[test]
    fn water_life_walk_needs_dry_shoulders_and_a_continuous_grade() {
        let p = DVec2::ZERO;
        assert!(Stroll::on_sand(p, DVec2::X, "gap", &|q| (q.y != 4.0).then_some(1.0)).is_none());
        assert!(Stroll::on_sand(p, DVec2::X, "edge", &|q| (q.x < 0.3).then_some(1.0)).is_none());
        assert!(Stroll::on_sand(p, DVec2::X, "grade", &|q| Some(1.0 + 0.3 * q.y)).is_none());
    }

    #[test]
    fn water_life_rejects_slopes_and_ambiguous_banks() {
        assert!(footing(DVec2::ZERO, &|p| Some(p.x * 0.5)).is_none());
        assert!(facing(DVec2::ZERO, &|_| Some(-5.0)).is_none());
        let island = facing(DVec2::X, &|p| Some(p.length() - 5.0));
        assert_eq!(island, Some(DVec2::X));
    }
}
