//! Diagnostic clearance of the posed skin against the installed cup.
//! These optional samples are independent of the padded bones used by IK.
use super::*;
use eo_agents::pose_pool::{InteractionDiagnostics, J_L_HAND, J_R_HAND, live_bind};
use eo_agents::{M_ROLE_BODY_SKIN, M_ROLE_NONE, vertex_role};
use eo_sim::interaction::{HandAction, Use, belonging};
use eo_sim::output::{HeldPropKind, NpcRichState};
use std::io::{BufWriter, Write};

#[derive(Clone, Copy)]
struct Side {
    a: Vec3,
    u: Vec3,
    v: Vec3,
    lo: Vec3,
    hi: Vec3,
}

impl Side {
    // Closest point on the triangle, including its edges and corners.
    fn distance_squared(&self, p: Vec3) -> f32 {
        let d = p - self.a;
        let n = self.u.cross(self.v);
        let normal_sq = n.length_squared();
        if normal_sq > 0. {
            let a = d.cross(self.v).dot(n);
            let b = self.u.cross(d).dot(n);
            if a >= 0. && b >= 0. && a + b <= normal_sq {
                return n.dot(d).powi(2) / normal_sq;
            }
        }
        let edge = |start: Vec3, delta: Vec3| {
            let t = (start.dot(delta) / delta.length_squared().max(1e-18)).clamp(0., 1.);
            (start - t * delta).length_squared()
        };
        edge(d, self.u).min(edge(d, self.v)).min(edge(d - self.u, self.v - self.u))
    }
}

pub(super) struct Shell(Vec<Side>);

impl Shell {
    pub fn read(lib: &Library, model: u32) -> Self {
        let mut sides = Vec::new();
        for &index in &lib.models[model as usize].meshes {
            let mesh = &lib.meshes[index as usize];
            let position =
                |idx: u32| Vec3::from(lib.vertices[mesh.base_vertex as usize + idx as usize].pos);
            let indices = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
            for face in indices.chunks_exact(3) {
                let a = position(face[0]);
                let u = position(face[1]) - a;
                let v = position(face[2]) - a;
                let lo = a.min(a + u).min(a + v);
                let hi = a.max(a + u).max(a + v);
                sides.push(Side { a, u, v, lo, hi });
            }
        }
        Self(sides)
    }

    // Intersect the ray from the cup axis to the vertex with every layer.
    // The last hit finds the outside of the sleeve, even over a seam.
    fn radial_gap(&self, p: Vec3) -> Option<f32> {
        Self::ray_gap(&self.0, p)
    }

    fn ray_gap(sides: &[Side], p: Vec3) -> Option<f32> {
        let origin = Vec3::Y * p.y;
        let ray = (p - origin).try_normalize()?;
        let mut radius = 0.0f32;
        for Side { a, u, v, .. } in sides {
            let h = ray.cross(*v);
            let det = u.dot(h);
            if det.abs() <= 1e-11 {
                continue;
            }
            let w = origin - *a;
            let s = w.dot(h) / det;
            if !(-1e-5..=1.00001).contains(&s) {
                continue;
            }
            let k = w.cross(*u);
            let t = ray.dot(k) / det;
            if t >= -1e-5 && s + t <= 1.00001 {
                radius = radius.max(v.dot(k) / det);
            }
        }
        (radius > 0.).then(|| p.distance(origin) - radius)
    }

    // The detail audit orders the triangles by their lower height.
    fn closest_squared(&self, p: Vec3, mut best: f32) -> f32 {
        for face in &self.0 {
            let below = face.lo.y - p.y;
            if below > 0. && below * below >= best {
                break;
            }
            let above = p.y - face.hi.y;
            if above > 0. && above * above >= best {
                continue;
            }
            if p.distance_squared(p.clamp(face.lo, face.hi)) < best {
                best = best.min(face.distance_squared(p));
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inspect(
        &self,
        cast: &Cast,
        frame: &HeroFrameOutput,
        actor: &eo_agents::HeroInstanceData,
        model: u32,
        cup: &GpuAgent,
        vertices: std::ops::Range<usize>,
    ) -> Result<serde_json::Value> {
        let lib = &cast.library;
        let bind = live_bind(lib, model).context("missing hand bind")?;
        let base = Vec3::from(cup.pos);
        let local = |p: Vec3| {
            let point = Vec3::from_slice(&actor.pos_scale)
                + Quat::from_array(actor.rot) * (p * actor.pos_scale[3]);
            Quat::from_array(cup.rot).inverse() * (point - base) / cup.scale
        };
        let joint = |j: usize| {
            let row = (actor.rig_info[0] as usize * HERO_MAX_JOINTS + j) * 3;
            let rest = Vec3::from(bind[j]).extend(1.);
            local(Vec3::from_array(std::array::from_fn(|k| {
                Vec4::from(frame.live_bones[row + k]).dot(rest)
            })))
        };
        let left = joint(J_L_HAND).length_squared() < joint(J_R_HAND).length_squared();
        let wrist = if left { J_L_HAND } else { J_R_HAND };
        // Wrist, then three joints for each digit, starting at the thumb.
        let joints = (wrist..wrist + 16)
            .map(|j| joint(j).to_array())
            .collect::<Vec<_>>();
        let mut gaps: [Option<f32>; 16] = [None; 16];
        let mut hits = [0usize; 16];
        for i in vertices {
            let v = &lib.vertices[i];
            let strongest = v
                .weights
                .iter()
                .enumerate()
                .max_by_key(|(_, w)| *w)
                .unwrap()
                .0;
            let j = v.joints[strongest] as usize;
            if !(wrist..wrist + 16).contains(&j) {
                continue;
            }
            let point = local(cast.skin(frame, actor, i).0);
            if let Some(gap) = self.radial_gap(point) {
                let index = j - wrist;
                let gap = gap * cup.scale;
                hits[index] += 1;
                gaps[index] = Some(gap.min(gaps[index].unwrap_or(gap)));
            }
        }
        Ok(serde_json::json!({
            "left": left, "local_m": joints, "radial_gap_m": gaps, "tested": hits
        }))
    }
}

/// The grip chart has one entry for the palm, then thumb through little
/// finger. A missing radial ray is distinct from a measured zero gap.
#[derive(Default, serde::Serialize)]
struct Digit {
    vertices: usize,
    rays: usize,
    radial_gap_m: Option<f32>,
    nearest_surface_m: Option<f32>,
    nearest_vertex_m: Option<[f32; 3]>,
}

#[derive(Clone, Copy, PartialEq)]
struct Phase {
    left: bool,
    attached: bool,
    closed: bool,
    action: Option<HandAction>,
}

impl Phase {
    fn due(self, tick: usize, prior: Option<(usize, Self)>) -> bool {
        let Some((last, old)) = prior else { return true };
        // The primary hand and carry diagnostics can both report the
        // same grip on a two-cup frame. Count that hand just once.
        if last == tick && old.left == self.left {
            return false;
        }
        tick % 6 == 0 || old != self || tick.saturating_sub(last) > 6
    }
}

// A radial ray is horizontal. Only triangles crossing its height band
// can contribute. Use the complete surface for the Euclidean distance.
struct Bands {
    low: f32,
    high: f32,
    radius: f32,
    slices: [Vec<Side>; 32],
}

impl Bands {
    fn new(shell: &Shell) -> Self {
        let low = shell.0.iter().map(|f| f.lo.y).fold(f32::INFINITY, f32::min);
        let high = shell.0.iter().map(|f| f.hi.y).fold(f32::NEG_INFINITY, f32::max);
        let radius = shell.0.iter().flat_map(|f| [f.a, f.a + f.u, f.a + f.v])
            .map(|p| p.x.hypot(p.z)).fold(0., f32::max);
        let mut bands = Self {
            low,
            high,
            radius,
            slices: std::array::from_fn(|_| Vec::new()),
        };
        for &side in &shell.0 {
            let start = bands.index(side.lo.y - 1e-5);
            let end = bands.index(side.hi.y + 1e-5);
            for slice in &mut bands.slices[start..=end] {
                slice.push(side);
            }
        }
        bands
    }

    fn index(&self, height: f32) -> usize {
        let u = (height - self.low) / (self.high - self.low).max(1e-6);
        ((u * self.slices.len() as f32) as usize).min(self.slices.len() - 1)
    }

    fn gap(&self, point: Vec3) -> Option<f32> {
        if point.y < self.low - 1e-5 || point.y > self.high + 1e-5 {
            return None;
        }
        Shell::ray_gap(&self.slices[self.index(point.y)], point)
    }

    fn lower_bound_squared(&self, point: Vec3) -> f32 {
        let radial = (point.x.hypot(point.z) - self.radius).max(0.);
        let vertical = (self.low - point.y).max(point.y - self.high).max(0.);
        radial * radial + vertical * vertical
    }
}

pub(super) struct SkinAudit {
    log: BufWriter<std::fs::File>,
    cup: u32,
    shell: Shell,
    bands: Bands,
    // Only index the relevant hand on the first observation of this
    // draw range. No cached skin or pose survives into the next frame.
    hands: BTreeMap<(u32, u32, bool), Vec<(usize, usize)>>,
    prior: BTreeMap<(u32, u64), (usize, Phase)>,
}

impl SkinAudit {
    pub fn new(lib: &Library, dir: &Path) -> Result<Self> {
        let slot = eo_agents::props::prop_slot(HeldPropKind::CoffeeCup).context("no drink slot")?;
        let cup = *lib.meta.handheld_prop_models.get(slot).context("missing cup model")?;
        let mut shell = Shell::read(lib, cup);
        shell.0.sort_by(|a, b| a.lo.y.total_cmp(&b.lo.y));
        Ok(Self {
            cup,
            bands: Bands::new(&shell),
            shell,
            log: BufWriter::new(std::fs::File::create(dir.join("skin_contacts.jsonl"))?),
            hands: BTreeMap::new(),
            prior: BTreeMap::new(),
        })
    }

    pub fn flush(&mut self) -> Result<()> {
        self.log.flush()?;
        Ok(())
    }

    pub fn sample(
        &mut self,
        cast: &Cast,
        frame: &HeroFrameOutput,
        instances: &[GpuAgent],
        pose: &InteractionDiagnostics,
        rich: &NpcRichState,
        tick: usize,
    ) -> Result<()> {
        let Some(actor) = frame.instances.iter().find(|a| a.mesh_slice[3] == pose.agent_index) else {
            return Ok(());
        };
        let model = instances[pose.agent_index as usize].model;
        let Some(bind) = live_bind(&cast.library, model) else { return Ok(()) };
        let main = pose.object_id.zip(pose.object_world)
            .map(|(id, centre)| (id, centre, pose.hand_weight, pose.object_attached));
        let other = pose.carry.and_then(|h| h.object_world.map(|centre| {
            (h.object_id, centre, h.hand_weight, !pose.carry_supported)
        }));
        // A resting cup may outlast its hand target. This example
        // writes a zero-origin packet. Only follow a known guest's cup,
        // never a nearby cup or a worker's next order.
        let owned = belonging(pose.citizen_id, Use::Carry);
        let rest = (rich.set_down.iter().all(|v| v.is_finite())
            && self.prior.contains_key(&(pose.citizen_id, owned))
            && main.is_none_or(|h| h.0 != owned)
            && other.is_none_or(|h| h.0 != owned))
            .then_some((owned, rich.set_down, 0., false));
        for (id, centre, weight, attached) in [main, other, rest].into_iter().flatten() {
            // Resolve the hand by object identity, never by which wrist
            // happens to be closest when both hands cross during pickup.
            let target = rich.interaction.and_then(|p| {
                [p.hand, p.carry].into_iter().flatten().find(|h| h.object_id == id)
            });
            let key = (pose.citizen_id, id);
            let prior = self.prior.get(&key).copied();
            let Some(left) = target.map(|h| h.left).or_else(|| prior.map(|(_, p)| p.left)) else {
                continue;
            };
            let phase = Phase {
                left,
                attached,
                closed: weight >= 0.99,
                action: target.map(|h| h.action),
            };
            // Ten samples per second on the 60 Hz clock plus the first
            // displayed frame of every contact or change of custody.
            if !phase.due(tick, prior) {
                continue;
            }
            let mut cups = instances.iter().filter(|c| {
                c.model == self.cup && Vec3::from(c.pos).distance_squared(centre.into()) < 0.002f32.powi(2)
            });
            let Some(cup) = cups.next() else { continue };
            if cups.next().is_some() {
                // Coincident objects cannot be attributed to a single hand.
                continue;
            }
            self.prior.insert(key, (tick, phase));
            let wrist = if left { J_L_HAND } else { J_R_HAND };
            let [start, count, ..] = actor.mesh_slice;
            let members = self.hands.entry((start, count, left)).or_insert_with(|| {
                let mut indices = Vec::new();
                for i in start as usize..(start + count) as usize {
                    let v = &cast.library.vertices[i];
                    if !matches!(vertex_role(v.tag), M_ROLE_BODY_SKIN | M_ROLE_NONE) {
                        continue;
                    }
                    let k = (0..4).max_by_key(|&k| v.weights[k]).unwrap();
                    let joint = v.joints[k] as usize;
                    if (wrist..wrist + 16).contains(&joint) {
                        let digit = (joint - wrist + 2) / 3;
                        indices.push((i, digit));
                    }
                }
                indices
            });
            let origin = Vec3::from_slice(&actor.pos_scale);
            let rotation = Quat::from_array(actor.rot);
            let inverse = Quat::from_array(cup.rot).inverse();
            let local = |p: Vec3| {
                inverse * (origin + rotation * (p * actor.pos_scale[3]) - Vec3::from(cup.pos))
            };
            let joint = |j: usize| {
                let row = (actor.rig_info[0] as usize * HERO_MAX_JOINTS + j) * 3;
                let rest = Vec3::from(bind[j]).extend(1.);
                local(Vec3::from_array(std::array::from_fn(|k| {
                    Vec4::from(frame.live_bones[row + k]).dot(rest)
                })))
            };
            let wrist_m = joint(wrist);
            let fingers = (joint(wrist + 7) - wrist_m).normalize_or_zero();
            let lateral = joint(wrist + 4) - joint(wrist + 13);
            let palm = lateral.cross(fingers).normalize_or_zero() * if left { -1. } else { 1. };
            let mut digits: [Digit; 6] = std::array::from_fn(|_| Digit::default());
            let mut nearest = [f32::INFINITY; 6];
            for &(i, digit) in members.iter() {
                let point = local(cast.skin(frame, actor, i).0);
                let p = point / cup.scale;
                let d = &mut digits[digit];
                d.vertices += 1;
                let best = if self.bands.lower_bound_squared(p) < nearest[digit] {
                    self.shell.closest_squared(p, nearest[digit])
                } else {
                    nearest[digit]
                };
                if best < nearest[digit] {
                    nearest[digit] = best;
                    d.nearest_surface_m = Some(best.sqrt() * cup.scale);
                    d.nearest_vertex_m = Some(point.to_array());
                }
                if let Some(gap) = self.bands.gap(p) {
                    let gap = gap * cup.scale;
                    d.rays += 1;
                    d.radial_gap_m = Some(d.radial_gap_m.map_or(gap, |old| old.min(gap)));
                }
            }
            serde_json::to_writer(&mut self.log, &serde_json::json!({
                "tick": tick, "cid": pose.citizen_id, "model": model, "object": id,
                "left": left, "weight": weight, "closed": phase.closed, "attached": attached,
                "action": phase.action.map(|a| format!("{a:?}")),
                "sip_phase": (rich.activity_hint == eo_sim::output::NpcActivityHint::SitDrink)
                    .then_some(rich.hint_progress),
                "cup_world_m": cup.pos, "cup_rotation": cup.rot, "cup_scale": cup.scale,
                "wrist_local_m": wrist_m.to_array(), "fingers_local": fingers.to_array(),
                "palm_normal_local": palm.to_array(), "digits": digits,
            }))?;
            writeln!(self.log)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skin_audit_counts_a_shared_grip_once_but_keeps_custody_changes() {
        let held = Phase { left: true, attached: true, closed: true, action: Some(HandAction::Carry) };
        let prior = Some((24, held));
        assert!(held.due(24, None));
        assert!(!held.due(24, prior));
        assert!(!held.due(26, prior));
        assert!(held.due(30, prior));
        assert!(Phase { left: false, ..held }.due(24, prior));
        assert!(Phase { attached: false, ..held }.due(26, prior));
    }

    #[test]
    fn skin_bands_keep_the_outermost_layer_and_the_sign_of_the_gap() {
        let shell = Shell([0.035, 0.041].into_iter().map(|x| {
            let a = Vec3::new(x, -0.025, -0.05);
            let u = 0.05 * Vec3::Y;
            let v = 0.10 * Vec3::Z;
            Side { a, u, v, lo: a, hi: a + u + v }
        }).collect());
        let bands = Bands::new(&shell);
        for y in [-0.025, -0.024, -0.012, 0.] {
            for x in [0.038, 0.041, 0.048] {
                let point = Vec3::new(x, y, 0.);
                let gap = bands.gap(point).unwrap();
                assert!((gap - (x - 0.041)).abs() < 1e-6);
                assert_eq!(Some(gap), shell.radial_gap(point));
            }
        }
        assert!(bands.gap(Vec3::new(0.05, 0.026, 0.)).is_none());
    }

    #[test]
    fn skin_distance_includes_face_edge_and_corner_without_a_radial_ray() {
        let a = Vec3::ZERO;
        let u = Vec3::X;
        let v = Vec3::Z;
        let shell = Shell(vec![Side { a, u, v, lo: a, hi: u + v }]);
        for (point, expected) in [
            (Vec3::new(0.25, 0.2, 0.25), 0.04),
            (Vec3::new(0.75, 0.2, 0.75), 0.165),
            (Vec3::new(1.1, 0.2, -0.1), 0.06),
        ] {
            let d = shell.closest_squared(point, f32::INFINITY);
            assert!((d - expected).abs() < 1e-6);
            assert!(shell.radial_gap(point).is_none());
        }
    }
}
